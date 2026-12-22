"""
Export immutable video datasets from saved CVAT frame tags and corrected boxes.
"""

from __future__ import annotations

import configparser
import copy
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json

from dataset_builder.cvat_video_layout import (
    SPLITS,
    cache_shared_video,
    video_id_for_task,
    write_dataset_readme,
)
from dataset_builder.video_dataset import (
    VIDEO_ANNOTATION_FORMAT,
    write_standalone_exporter,
)


@dataclass(frozen=True)
class TaskSource:
    """
    Describe a CVAT video with an identity derived from its project and task.
    """

    task_id: int
    video_id: str
    filename: str
    split: str


@dataclass(frozen=True)
class TagFilter:
    """
    Match every required tag, optionally any alternative, and no excluded tags.
    """

    required: frozenset[str] = frozenset({"reviewed"})
    any_of: frozenset[str] = frozenset()
    excluded: frozenset[str] = frozenset()

    def matches(self, tags: set[str]) -> bool:
        """
        Evaluate frame-level tags without requiring a positive bounding box.
        """
        return (
            self.required <= tags
            and not (self.excluded & tags)
            and (not self.any_of or bool(self.any_of & tags))
        )

    def to_dict(self) -> dict:
        """
        Serialize the exact selection rule for a reproducible release.
        """
        return {
            key: sorted(getattr(self, key))
            for key in ("required", "any_of", "excluded")
        }


@dataclass(frozen=True)
class CvatLogin:
    """
    Retain local login configuration without exposing credentials in its repr.
    """

    url: str
    username: str = field(repr=False)
    password: str = field(repr=False)


DEFAULT_FILTER = TagFilter()


def read_login(path: Path) -> CvatLogin:
    """
    Read an ignored INI file without printing or propagating its secret contents.
    """
    config = configparser.ConfigParser(interpolation=None)
    try:
        with Path(path).open(encoding="utf-8") as stream:
            config.read_file(stream)
        section = config["cvat"]
        url = section.get("url", "http://localhost:8080").rstrip("/")
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
        ):
            raise ValueError
        username, password = section["username"], section["password"]
        if not username or not password:
            raise ValueError
    except (OSError, configparser.Error, KeyError, ValueError):
        raise ValueError(
            "Cannot read CVAT login file; require [cvat], username, password, and a valid url"
        ) from None
    return CvatLogin(url, username, password)


class CvatExportClient:
    """
    Read metadata and request exports without any annotation mutation endpoints.
    """

    def __init__(self, login: CvatLogin) -> None:
        """
        Authenticate once and keep the resulting token only in memory.
        """
        self.base_url = login.url
        self._token = ""
        response = self._json(
            "/auth/login",
            {
                "username": login.username,
                "password": login.password,
            },
        )
        self._token = response["key"]

    def _open(self, endpoint: str, body: dict | None = None):
        """
        Restrict POSTs to authentication and dataset-export initialization.
        """
        if body is not None and not (
            endpoint == "/auth/login"
            or re.fullmatch(r"/tasks/\d+/dataset/export\?.+", endpoint)
        ):
            raise ValueError("Only login and export requests may use POST")
        headers = {"Authorization": f"Token {self._token}"} if self._token else {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + "/api" + endpoint,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        return urllib.request.urlopen(request, timeout=60)

    def _json(self, endpoint: str, body: dict | None = None) -> dict:
        """
        Decode an API response without saving request headers or login data.
        """
        with self._open(endpoint, body) as response:
            return json.load(response)

    def discover_sources(
        self,
        project_id: int,
        *,
        task_ids: tuple[int, ...] | None = None,
    ) -> tuple[TaskSource, ...]:
        """
        Discover a project's video tasks and splits with stable neutral identities.
        """
        if not isinstance(project_id, int) or project_id <= 0:
            raise ValueError("Set project_id to a positive CVAT project ID")
        if task_ids is not None and (
            not task_ids
            or len(set(task_ids)) != len(task_ids)
            or any(not isinstance(task_id, int) or task_id <= 0 for task_id in task_ids)
        ):
            raise ValueError("Use distinct positive task IDs, or None for all tasks")
        self._json(f"/projects/{project_id}")
        tasks = []
        page = 1
        while True:
            query = urllib.parse.urlencode(
                {"project_id": project_id, "page_size": 100, "page": page}
            )
            result = self._json(f"/tasks?{query}")
            for task in result["results"]:
                if task["project_id"] != project_id:
                    raise ValueError("CVAT returned a task from another project")
                if task_ids is None or task["id"] in task_ids:
                    tasks.append(task)
            if not result.get("next"):
                break
            page += 1
        found = {task["id"] for task in tasks}
        if task_ids is not None and set(task_ids) != found:
            raise ValueError(
                f"Tasks are missing from project {project_id}: "
                f"{sorted(set(task_ids) - found)}"
            )
        if not tasks:
            raise ValueError(f"Project {project_id} has no selected tasks")
        sources = tuple(
            _video_source(
                task,
                self._json(f"/tasks/{task['id']}/data/meta"),
            )
            for task in sorted(tasks, key=lambda task: task["id"])
        )
        _validate_sources(sources)
        return sources

    def _download_xml(self, task_id: int, destination: Path, timeout: float) -> None:
        """
        Download native image-style XML with expanded tracks and frame tags.
        """
        query = urllib.parse.urlencode(
            {
                "format": "CVAT for images 1.1",
                "save_images": "false",
                "location": "local",
            }
        )
        request_id = self._json(f"/tasks/{task_id}/dataset/export?{query}", {})["rq_id"]
        deadline = time.monotonic() + timeout
        while True:
            result = self._json("/requests/" + urllib.parse.quote(request_id, safe=""))
            if result["status"] == "failed":
                raise RuntimeError(f"CVAT export failed for task {task_id}")
            if result["status"] == "finished":
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CVAT export timed out for task {task_id}")
            time.sleep(1)
        url = urllib.parse.urlsplit(result["result_url"])
        origin = urllib.parse.urlsplit(self.base_url)
        if (url.scheme, url.netloc) != (origin.scheme, origin.netloc):
            raise ValueError("Expected a local CVAT download on the configured server")
        request = urllib.request.Request(
            result["result_url"],
            headers={"Authorization": f"Token {self._token}"},
        )
        with tempfile.TemporaryFile() as archive:
            with urllib.request.urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, archive)
            archive.seek(0)
            with zipfile.ZipFile(archive) as zipped:
                names = [
                    name
                    for name in zipped.namelist()
                    if Path(name).name == "annotations.xml"
                ]
                if len(names) != 1:
                    raise ValueError("CVAT export must contain one annotations.xml")
                with zipped.open(names[0]) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)

    def download_snapshot(
        self,
        cache_root: Path,
        sources: tuple[TaskSource, ...],
        *,
        project_id: int,
        timeout: float = 1200,
    ) -> Path:
        """
        Cache consistent per-task exports and source mapping for repeated filters.
        """
        sources = tuple(
            replace(source, video_id=video_id_for_task(project_id, source.task_id))
            for source in sources
        )
        _validate_sources(sources)
        cache_root = Path(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="snapshot_", dir=cache_root))
        snapshot = {
            "schema_version": 1,
            "base_url": self.base_url,
            "project_id": project_id,
            "created_at": datetime.now(UTC).isoformat(),
            "cvat_version": self._json("/server/about")["version"],
            "tasks": [],
        }
        write_json(output / "snapshot.json", snapshot)
        for source in sources:
            before = self._json(f"/tasks/{source.task_id}")
            meta = self._json(f"/tasks/{source.task_id}/data/meta")
            if before["project_id"] != project_id:
                raise ValueError(
                    f"Task {source.task_id} is not the configured project video"
                )
            if _video_source(before, meta) != source:
                raise ValueError(f"Task {source.task_id} video or split changed")
            xml = output / f"task_{source.task_id}.xml"
            self._download_xml(source.task_id, xml, timeout)
            after = self._json(f"/tasks/{source.task_id}")
            if before["updated_date"] != after["updated_date"]:
                raise RuntimeError(
                    f"Task {source.task_id} changed during export; save and retry"
                )
            frame = meta["frames"][0]
            snapshot["tasks"].append(
                {
                    **asdict(source),
                    "task_name": before["name"],
                    "width": frame["width"],
                    "height": frame["height"],
                    "size": meta["size"],
                    "updated_date": after["updated_date"],
                    "xml_path": xml.name,
                    "xml_sha256": file_digest(xml),
                }
            )
            write_json(output / "snapshot.json", snapshot)
            print(f"Downloaded saved annotations for Task {source.task_id}", flush=True)
        snapshot["status"] = "completed"
        write_json(output / "snapshot.json", snapshot)
        return output


def _video_source(task: dict, meta: dict) -> TaskSource:
    """
    Validate an unsampled video task and normalize its CVAT subset to a split.
    """
    if task["mode"] != "interpolation" or len(meta["frames"]) != 1:
        raise ValueError(f"Task {task['id']} must contain one video")
    filename = Path(meta["frames"][0]["name"]).name
    if Path(filename).suffix.casefold() != ".mp4":
        raise ValueError(f"Task {task['id']} must reference a local MP4 video")
    if (
        meta["start_frame"] != 0
        or meta["stop_frame"] != meta["size"] - 1
        or meta["frame_filter"] not in ("", "step=1")
        or meta["deleted_frames"]
    ):
        raise ValueError("Require unsampled video frames starting at zero")
    split = {
        "train": "train",
        "validation": "val",
        "val": "val",
        "test": "test",
    }.get(task["subset"].strip().casefold())
    if split is None:
        raise ValueError(
            f"Task {task['id']} needs a Train, Validation/Val, or Test subset in CVAT"
        )
    return TaskSource(
        task["id"], video_id_for_task(task["project_id"], task["id"]), filename, split
    )


def _validate_sources(sources: tuple[TaskSource, ...]) -> None:
    """
    Prevent ambiguous identities, split leakage, and unsafe relative filenames.
    """
    if not sources:
        raise ValueError("Require at least one video source")
    for key in ("task_id", "video_id", "filename"):
        if len({getattr(source, key) for source in sources}) != len(sources):
            raise ValueError(f"Duplicate source {key}")
    for source in sources:
        if (
            source.split not in ("train", "val", "test")
            or Path(source.filename).name != source.filename
            or not re.fullmatch(r"[A-Za-z0-9_-]+", source.video_id)
        ):
            raise ValueError("Invalid video identity, filename, or split")


def _snapshot(directory: Path) -> dict:
    """
    Verify saved native exports before selecting frames or building a release.
    """
    data = read_json(Path(directory) / "snapshot.json")
    if data.get("status") != "completed" or data.get("schema_version") != 1:
        raise ValueError("Require a complete CVAT snapshot")
    for task in data["tasks"]:
        task["video_id"] = video_id_for_task(data["project_id"], task["task_id"])
    sources = tuple(
        TaskSource(**{key: task[key] for key in TaskSource.__dataclass_fields__})
        for task in data["tasks"]
    )
    _validate_sources(sources)
    for task in data["tasks"]:
        if Path(task["xml_path"]).name != task["xml_path"]:
            raise ValueError("Snapshot XML must be a local file")
        if file_digest(Path(directory) / task["xml_path"]) != task["xml_sha256"]:
            raise ValueError("Snapshot annotation digest changed")
    return data


def snapshot_sources(
    snapshot_dir: Path,
    *,
    project_id: int,
    task_ids: tuple[int, ...] | None = None,
) -> tuple[TaskSource, ...]:
    """
    Reuse verified sources only when the snapshot matches the intended project.
    """
    snapshot = _snapshot(snapshot_dir)
    if snapshot["project_id"] != project_id:
        raise ValueError(
            f"Snapshot belongs to project {snapshot['project_id']}, "
            f"not the selected project {project_id}"
        )
    if task_ids is not None and set(task_ids) != {
        task["task_id"] for task in snapshot["tasks"]
    }:
        raise ValueError(
            "Snapshot tasks differ from TASK_IDS; download a fresh snapshot"
        )
    return tuple(
        TaskSource(**{key: task[key] for key in TaskSource.__dataclass_fields__})
        for task in snapshot["tasks"]
    )


def _images(path: Path, task: dict) -> Iterator[tuple[int, ET.Element]]:
    """
    Stream original video frame indices; expand tracks through CVAT's exporter.
    """
    context = ET.iterparse(path, events=("start", "end"))
    _, root = next(context)
    seen = set()
    for event, element in context:
        if event != "end":
            continue
        if element.tag == "track":
            raise ValueError(
                "Use CVAT for images 1.1 to expand tracks and preserve tags"
            )
        if element.tag != "image":
            continue
        frame = int(element.attrib["id"])
        name = Path(element.attrib["name"]).name
        match = re.fullmatch(r"frame_(\d+)(?:\.[^.]+)?", name)
        if (
            not match
            or int(match[1]) != frame
            or frame in seen
            or not 0 <= frame < task["size"]
            or int(element.attrib["width"]) != task["width"]
            or int(element.attrib["height"]) != task["height"]
        ):
            raise ValueError("Invalid original frame mapping or dimensions")
        seen.add(frame)
        yield frame, element
        root.clear()
        element.clear()


def selection_summary(
    snapshot_dir: Path, rule: TagFilter = DEFAULT_FILTER
) -> list[dict]:
    """
    Count matching frames and their tags without creating a dataset version.
    """
    snapshot = _snapshot(snapshot_dir)
    result = []
    for task in snapshot["tasks"]:
        counts = Counter()
        selected = 0
        for _, image in _images(Path(snapshot_dir) / task["xml_path"], task):
            tags = {tag.attrib["label"] for tag in image.findall("tag")}
            counts.update(tags)
            selected += rule.matches(tags)
        result.append(
            {
                "task_id": task["task_id"],
                "video_id": task["video_id"],
                "split": task["split"],
                "selected_frames": selected,
                "tag_counts": dict(counts),
            }
        )
    return result


def _probe_video(path: Path, ffprobe: str) -> dict:
    """
    Read actual video dimensions, nominal FPS, and container frame count.
    """
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    stream = json.loads(
        subprocess.run(command, capture_output=True, check=True).stdout
    )["streams"][0]
    if stream.get("nb_frames", "N/A") == "N/A":
        command[1:1] = ["-count_frames"]
        command[command.index("-show_entries") + 1] += ",nb_read_frames"
        stream = json.loads(
            subprocess.run(command, capture_output=True, check=True).stdout
        )["streams"][0]
        stream["nb_frames"] = stream["nb_read_frames"]
    fps = float(Fraction(stream["avg_frame_rate"]))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Require finite positive video FPS")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(stream["nb_frames"]),
        "fps": fps,
    }


def _metadata(path: Path) -> ET.Element:
    """
    Copy native XML metadata while omitting user-identifying owner information.
    """
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "meta":
            meta = copy.deepcopy(element)
            for parent in meta.iter():
                for child in list(parent):
                    if child.tag in ("owner", "assignee"):
                        parent.remove(child)
            return meta
    raise ValueError("Native CVAT XML is missing metadata")


def snapshot_detection_labels(snapshot_dir: Path) -> tuple[str, ...]:
    """
    Read detection categories from a verified snapshot, excluding frame-tag labels.
    """
    snapshot = _snapshot(snapshot_dir)
    return tuple(
        sorted(
            {
                label.findtext("name")
                for task in snapshot["tasks"]
                for label in _metadata(Path(snapshot_dir) / task["xml_path"]).findall(
                    ".//labels/label"
                )
                if label.findtext("type") in ("rectangle", "bbox", "any")
                and label.findtext("name")
            }
        )
    )


def _export_video(
    xml: Path,
    task: dict,
    rule: TagFilter,
    target: Path,
    object_labels: tuple[str, ...],
    first_image_id: int,
    first_annotation_id: int,
    track_ids: dict[tuple[str, int], int],
    video_filepath: str,
) -> tuple[dict, list[dict], dict]:
    """
    Write sparse native XML and COCO boxes with all selected frame tags retained.
    """
    video_id = task["video_id"]
    xml_path = Path("annotations/cvat") / task["split"] / video_id / "annotations.xml"
    coco_path = Path("annotations/coco") / f"instances_{task['split']}.json"
    (target / xml_path).parent.mkdir(parents=True)
    coco = {
        "info": {"description": "Reviewed CVAT video frames"},
        "licenses": [],
        "images": [],
        "videos": [
            {
                "video_id": video_id,
                "filepath": video_filepath,
                "width": task["width"],
                "height": task["height"],
            }
        ],
        "annotations": [],
        "categories": [
            {"id": index + 1, "name": name, "supercategory": ""}
            for index, name in enumerate(object_labels)
        ],
    }
    category_ids = {category["name"]: category["id"] for category in coco["categories"]}
    frames = []
    with (target / xml_path).open("x", encoding="utf-8") as output:
        output.write(
            '<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n<version>1.1</version>\n'
        )
        output.write(ET.tostring(_metadata(xml), encoding="unicode") + "\n")
        for frame, image in _images(xml, task):
            tags = sorted({tag.attrib["label"] for tag in image.findall("tag")})
            if not rule.matches(set(tags)):
                continue
            # Preserve native tags and attributes, but only the requested object labels.
            for child in list(image):
                if child.tag != "tag" and child.get("label") not in category_ids:
                    image.remove(child)
            image_id = first_image_id + len(coco["images"])
            coco["images"].append(
                {
                    "id": image_id,
                    "frame_index": frame,
                    "video_id": video_id,
                    "frame_tags": tags,
                }
            )
            box_count = 0
            for box in image:
                if box.tag == "tag":
                    continue
                if box.tag != "box" or float(box.get("rotation", "0")) != 0:
                    raise ValueError(
                        "Detection export requires axis-aligned rectangle boxes"
                    )
                x1, y1, x2, y2 = [
                    float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")
                ]
                if (
                    not all(math.isfinite(value) for value in (x1, y1, x2, y2))
                    or not 0 <= x1 < x2 <= task["width"]
                    or not 0 <= y1 < y2 <= task["height"]
                ):
                    raise ValueError(f"Invalid bounding box on frame {frame}")
                attributes = {
                    child.attrib["name"]: child.text or ""
                    for child in box.findall("attribute")
                }
                attributes["occluded"] = box.get("occluded", "0") == "1"
                if "track_id" in box.attrib:
                    source_track_id = int(box.attrib["track_id"])
                    track_key = (video_id, source_track_id)
                    if track_key not in track_ids:
                        track_ids[track_key] = len(track_ids) + 1
                    attributes["track_id"] = track_ids[track_key]
                    attributes["source_track_id"] = source_track_id
                coco["annotations"].append(
                    {
                        "id": first_annotation_id + len(coco["annotations"]),
                        "image_id": image_id,
                        "category_id": category_ids[box.attrib["label"]],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                        "segmentation": [],
                        "attributes": attributes,
                    }
                )
                box_count += 1
            output.write(ET.tostring(image, encoding="unicode") + "\n")
            frames.append(
                {
                    "video_id": video_id,
                    "task_id": task["task_id"],
                    "frame_index": frame,
                    "coco_image_id": image_id,
                    "tags": tags,
                    "bbox_count": box_count,
                    "tag_attributes": [
                        {
                            "label": tag.get("label"),
                            "attributes": {
                                attribute.attrib["name"]: attribute.text or ""
                                for attribute in tag.findall("attribute")
                            },
                        }
                        for tag in image.findall("tag")
                    ],
                }
            )
        output.write("</annotations>\n")
    return {"cvat": xml_path.as_posix(), "coco": coco_path.as_posix()}, frames, coco


def export_reviewed_dataset(
    snapshot_dir: Path,
    video_dir: Path,
    exports_root: Path,
    version: str,
    *,
    dataset_name: str = "basketball_video",
    rule: TagFilter = DEFAULT_FILTER,
    object_labels: tuple[str, ...] = ("basketball",),
    ffprobe: str = "ffprobe",
) -> Path:
    """
    Publish a new version from selected saved frames, refusing any existing version.
    """
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Use a dataset version such as 0.1.1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", dataset_name):
        raise ValueError(
            "Use a dataset name containing letters, numbers, hyphens, or underscores"
        )
    if not rule.required and not rule.any_of:
        raise ValueError("Require a positive frame-tag selection rule")
    if not object_labels or len(set(object_labels)) != len(object_labels):
        raise ValueError("Require distinct detection labels")
    exports_root = Path(exports_root)
    dataset_root = exports_root / dataset_name
    final = dataset_root / f"v{version}"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite dataset version: {final}")
    snapshot = _snapshot(snapshot_dir)
    available_labels = set(snapshot_detection_labels(snapshot_dir))
    missing_labels = set(object_labels) - available_labels
    if missing_labels:
        raise ValueError(
            f"Detection labels missing from the snapshot: {sorted(missing_labels)}"
        )
    summary = selection_summary(snapshot_dir, rule)
    selected_ids = {row["task_id"] for row in summary if row["selected_frames"]}
    if not selected_ids:
        raise ValueError("No frames match the tag rule; no dataset version was created")
    dataset_root.mkdir(parents=True, exist_ok=True)
    lock = dataset_root / ".export.lock"
    with lock.open("x"):
        pass
    stage = None
    created_media = []
    published = False
    try:
        if final.exists():
            raise FileExistsError(final)
        stage = Path(tempfile.mkdtemp(prefix=f".{final.name}_", dir=dataset_root))
        for directory in ("annotations/cvat", "annotations/coco", "metadata"):
            (stage / directory).mkdir(parents=True)
        for split in ("train", "val", "test"):
            (dataset_root / "videos" / split).mkdir(parents=True, exist_ok=True)
            (stage / "annotations/cvat" / split).mkdir()
        manifest = {
            "schema_version": "1.4",
            "video_annotation_format": VIDEO_ANNOTATION_FORMAT,
            "layout_version": "2.0",
            "media_root": "..",
            "dataset_name": dataset_name,
            "dataset_version": version,
            "created_at": datetime.now(UTC).isoformat(),
            "selection_rule": rule.to_dict(),
            "cvat_version": snapshot["cvat_version"],
            "source_project_id": snapshot["project_id"],
            "snapshot_created_at": snapshot["created_at"],
            "task_selection": summary,
            "object_labels": list(object_labels),
            "coco_splits": {
                split: f"annotations/coco/instances_{split}.json"
                for split in ("train", "val", "test")
            },
            "review_metadata": "metadata/reviewed_frames.json",
            "videos": [],
        }
        review_frames = []
        splits = {"train": [], "val": [], "test": []}
        coco_splits = {
            split: {
                "info": {
                    "description": f"{dataset_name}: reviewed {split} frames",
                    "version": version,
                    "video_annotation_format": VIDEO_ANNOTATION_FORMAT,
                    "video_filepath_base": "dataset_root",
                    "frame_index_base": 0,
                },
                "licenses": [],
                "videos": [],
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": index + 1, "name": name, "supercategory": ""}
                    for index, name in enumerate(object_labels)
                ],
            }
            for split in splits
        }
        next_image_id = next_annotation_id = 1
        track_ids = {}
        for task in snapshot["tasks"]:
            if task["task_id"] not in selected_ids:
                continue
            candidates = (
                Path(video_dir) / task["filename"],
                Path(video_dir) / task["split"] / task["filename"],
                *(
                    dataset_root / "videos" / storage_split / task["filename"]
                    for storage_split in SPLITS
                ),
            )
            source = next((path for path in candidates if path.is_file()), None)
            if source is None:
                raise FileNotFoundError(f"Local video not found: {task['filename']}")
            probe = _probe_video(source, ffprobe)
            if (probe["width"], probe["height"], probe["frames"]) != (
                task["width"],
                task["height"],
                task["size"],
            ):
                raise ValueError(
                    f"Local video differs from CVAT metadata: {source.name}"
                )
            digest = file_digest(source)
            media_path, created = cache_shared_video(
                source, dataset_root, task["split"], digest
            )
            if created:
                created_media.append(dataset_root / media_path)
            video_path = Path("..") / media_path
            annotations, frames, coco = _export_video(
                Path(snapshot_dir) / task["xml_path"],
                task,
                rule,
                stage,
                object_labels,
                next_image_id,
                next_annotation_id,
                track_ids,
                media_path.as_posix(),
            )
            coco_splits[task["split"]]["videos"].extend(coco["videos"])
            coco_splits[task["split"]]["images"].extend(coco["images"])
            coco_splits[task["split"]]["annotations"].extend(coco["annotations"])
            next_image_id += len(coco["images"])
            next_annotation_id += len(coco["annotations"])
            indices = sorted(frame["frame_index"] for frame in frames)
            if len(indices) != next(
                row["selected_frames"]
                for row in summary
                if row["task_id"] == task["task_id"]
            ):
                raise ValueError("Snapshot selection changed during release generation")
            manifest["videos"].append(
                {
                    "video_id": task["video_id"],
                    "split": task["split"],
                    "video_path": video_path.as_posix(),
                    "sha256": digest,
                    "width": task["width"],
                    "height": task["height"],
                    "fps_nominal": probe["fps"],
                    "source_frame_count": task["size"],
                    "annotations": annotations,
                    "frame_mapping": {
                        "video_frame_index_base": 0,
                        "start_frame": indices[0],
                        "stop_frame_inclusive": indices[-1],
                        "frame_step": None,
                        "annotated_frame_count": len(indices),
                        "selected_frames": indices,
                    },
                    "cvat_task_id": task["task_id"],
                    "cvat_updated_date": task["updated_date"],
                    "source_xml_sha256": task["xml_sha256"],
                }
            )
            review_frames.extend(frames)
            splits[task["split"]].append(
                {"video_id": task["video_id"], "filepath": media_path.as_posix()}
            )
        for split, coco in coco_splits.items():
            write_json(stage / manifest["coco_splits"][split], coco, allow_nan=False)
        for video in manifest["videos"]:
            video["annotation_sha256"] = {
                kind: file_digest(stage / path)
                for kind, path in video["annotations"].items()
            }
        write_json(stage / "metadata/manifest.json", manifest, allow_nan=False)
        write_json(
            stage / "metadata/reviewed_frames.json",
            {
                "schema_version": 1,
                "selection_rule": rule.to_dict(),
                "frames": review_frames,
            },
            allow_nan=False,
        )
        write_json(stage / "metadata/splits.json", splits)
        if final.exists():
            raise FileExistsError(final)
        stage.rename(final)
        published = True
        write_standalone_exporter(dataset_root)
        write_dataset_readme(dataset_root)
        return final
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        if not published:
            for path in created_media:
                path.unlink()
        lock.unlink()
