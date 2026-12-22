"""
Generate independent CVAT rectangle shapes from native RF-DETR video predictions.
"""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json
from PIL import Image, ImageDraw

from .config import OUTPUT_ROOT, WORKSPACE_ROOT
from .video_inference import _frame_record

TASK_VIDEOS = {
    6: "basketball-dribbling-30_47_03.mp4",
    7: "basketball-dribbling-04_41_41.mp4",
    8: "basketball-handlling-05_36_55.mp4",
    9: "basketball-handling-07_23_39.mp4",
}


def _now() -> str:
    """
    Return a portable UTC observation timestamp.
    """
    return datetime.now(UTC).isoformat()


def _portable(path: Path | str) -> str:
    """
    Use workspace-relative artifact paths when the file belongs to this checkout.
    """
    path = Path(path).expanduser().resolve()
    return str(
        path.relative_to(WORKSPACE_ROOT)
        if path.is_relative_to(WORKSPACE_ROOT)
        else path
    )


class CvatReader:
    """
    Read task metadata and frames; authentication is the only POST operation.
    """

    def __init__(self, base_url: str, token: str) -> None:
        """
        Retain authentication in memory without including it in saved snapshots.
        """
        self.base_url = base_url.rstrip("/")
        self._token = token

    def _request(self, endpoint: str, body: dict | None = None) -> bytes:
        """
        Make an authenticated GET or the explicitly allowed login request.
        """
        if body is not None and endpoint != "/auth/login":
            raise ValueError("Only authentication may use POST")
        headers = {}
        if self._token:
            headers["Authorization"] = f"Token {self._token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + "/api" + endpoint,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()

    @classmethod
    def login(cls, base_url: str, username: str, password: str) -> CvatReader:
        """
        Exchange supplied credentials for an in-memory CVAT authentication token.
        """
        reader = cls(base_url, "")
        reader._token = json.loads(
            reader._request("/auth/login", {"username": username, "password": password})
        )["key"]
        return reader

    def snapshot(
        self, project_id: int, task_videos: dict[int, str] = TASK_VIDEOS
    ) -> dict:
        """
        Read source identity, frame mapping, labels, and existing annotation counts.
        """
        project = json.loads(self._request(f"/projects/{project_id}"))
        labels = []
        page = 1
        while True:
            result = json.loads(
                self._request(
                    f"/labels?project_id={project_id}&page_size=100&page={page}"
                )
            )
            labels.extend(result["results"])
            if not result["next"]:
                break
            page += 1
        basketball = [label for label in labels if label["name"] == "basketball"]
        if len(basketball) != 1 or basketball[0]["type"] not in ("rectangle", "any"):
            raise ValueError("Expected one basketball rectangle label in the project")
        tasks = []
        for task_id, filename in task_videos.items():
            task = json.loads(self._request(f"/tasks/{task_id}"))
            meta = json.loads(self._request(f"/tasks/{task_id}/data/meta"))
            annotations = json.loads(self._request(f"/tasks/{task_id}/annotations"))
            if task["project_id"] != project_id or len(meta["frames"]) != 1:
                raise ValueError(f"Task {task_id} is not the expected project video")
            frame = meta["frames"][0]
            if Path(frame["name"]).name != filename:
                raise ValueError(f"Task {task_id} source does not match {filename}")
            tasks.append(
                {
                    "id": task_id,
                    "name": task["name"],
                    "project_id": project_id,
                    "subset": task["subset"],
                    "source_name": filename,
                    "width": frame["width"],
                    "height": frame["height"],
                    "label_name": "basketball",
                    "label_id": basketball[0]["id"],
                    **{
                        key: meta[key]
                        for key in (
                            "size",
                            "start_frame",
                            "stop_frame",
                            "frame_filter",
                            "deleted_frames",
                        )
                    },
                    "annotation_counts": {
                        key: len(annotations[key])
                        for key in ("tags", "shapes", "tracks")
                    }
                    | {
                        "track_keyframes": sum(
                            len(track["shapes"]) for track in annotations["tracks"]
                        )
                    },
                }
            )
        return {
            "schema_version": 1,
            "base_url": self.base_url,
            "project_id": project_id,
            "project_name": project["name"],
            "observed_at": _now(),
            "tasks": tasks,
        }

    def frame(self, task_id: int, frame_index: int) -> Image.Image:
        """
        Read a compressed frame for comparison with the local decoded source.
        """
        data = self._request(
            f"/tasks/{task_id}/data?type=frame&number={frame_index}&quality=compressed"
        )
        return Image.open(io.BytesIO(data)).convert("RGB")


def select_small_checkpoint(
    runs_dir: Path, checkpoint_path: Path | None = None
) -> dict:
    """
    Select the newest eligible Small checkpoint or validate an explicit override.
    """
    from detection_evaluation import read_run_protocol, read_training_record

    candidates = (
        [Path(checkpoint_path).expanduser().resolve()]
        if checkpoint_path is not None
        else sorted(
            Path(runs_dir).glob("rfdetr_small*/checkpoint_best_total.pth"),
            key=lambda path: (path.stat().st_mtime_ns, path.as_posix()),
            reverse=True,
        )
    )
    rejected = {}
    for checkpoint in candidates:
        try:
            if checkpoint.name != "checkpoint_best_total.pth":
                raise ValueError("Pin the run's checkpoint_best_total.pth")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            run = checkpoint.parent
            protocol = read_run_protocol(run)
            training = read_training_record(run)
            if (
                protocol["model"] != "rfdetr_small"
                or protocol["logical_dataset"] != "basketball"
                or protocol["smoke_run"]
                or training["summary"]["status"] != "completed"
            ):
                raise ValueError("Expected a completed full-data Small basketball run")
            mapping = read_json(run / "dataset_manifest.json")["category_mapping"]
            if mapping["class_names"] != ["basketball"] or set(
                mapping["prediction_to_source"]
            ) != {"0"}:
                raise ValueError("Expected one basketball foreground class")
            return {
                "checkpoint": checkpoint.resolve(),
                "run_dir": run.resolve(),
                "resolution": protocol["training_settings"]["resolution"],
                "category_id": int(mapping["prediction_to_source"]["0"]),
                "rejected": rejected,
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            if checkpoint_path is not None:
                raise ValueError(
                    f"Invalid explicit checkpoint: {checkpoint}"
                ) from error
            rejected[_portable(checkpoint)] = str(error)
    raise FileNotFoundError(f"No eligible RF-DETR Small checkpoint: {rejected}")


def validate_inputs(
    snapshot: dict,
    video_dir: Path,
    task_videos: dict[int, str] = TASK_VIDEOS,
) -> list[dict]:
    """
    Check explicit task identities and unsampled video geometry before prediction.
    """
    if snapshot.get("schema_version") != 1:
        raise ValueError("Unsupported CVAT metadata snapshot schema")
    tasks = snapshot["tasks"]
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids) or set(ids) != set(task_videos):
        raise ValueError("Snapshot must contain exactly the configured task IDs")
    result = []
    for task in tasks:
        if (
            task["source_name"] != task_videos[task["id"]]
            or task["project_id"] != snapshot["project_id"]
            or task["label_name"] != "basketball"
        ):
            raise ValueError(f"Task {task['id']} identity or label does not match")
        if (
            task["size"] <= 0
            or task["start_frame"] != 0
            or task["stop_frame"] != task["size"] - 1
            or task["frame_filter"] not in ("", "step=1")
            or task["deleted_frames"]
        ):
            raise ValueError(f"Task {task['id']} requires unsampled, undeleted frames")
        path = Path(video_dir) / task["source_name"]
        if not path.is_file():
            raise FileNotFoundError(path)
        capture = cv2.VideoCapture(str(path))
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if (
                not capture.isOpened()
                or width <= 0
                or height <= 0
                or (width, height) != (task["width"], task["height"])
                or not math.isfinite(fps)
                or fps <= 0
            ):
                raise ValueError(f"Invalid video geometry or FPS: {path}")
            result.append(
                {
                    "task_id": task["id"],
                    "fps": fps,
                    "reported_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                }
            )
        finally:
            capture.release()
    return result


def _boxes(record: dict, task: dict, threshold: float) -> tuple[list, int, int]:
    """
    Clip finite source boxes for XML while retaining raw geometry in the log.
    """
    boxes, clipped, rejected = [], 0, 0
    for detection in record["detections"]:
        x, y, width, height = detection["bbox"]
        score = detection["confidence"]
        if not all(math.isfinite(value) for value in (x, y, width, height, score)):
            raise ValueError("Non-finite prediction geometry or confidence")
        if not 0 <= score <= 1 or detection["class_name"] != task["label_name"]:
            raise ValueError("Invalid prediction confidence or label")
        if score < threshold:
            continue
        raw = (x, y, x + width, y + height)
        if not all(math.isfinite(value) for value in raw):
            raise ValueError("Non-finite prediction corners")
        box = tuple(
            max(0.0, min(value, bound))
            for value, bound in zip(
                raw, (task["width"], task["height"]) * 2, strict=True
            )
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            rejected += 1
            continue
        clipped += box != raw
        boxes.append((box, score))
    return boxes, clipped, rejected


def validate_cvat_xml(path: Path, task: dict, frame_count: int) -> dict:
    """
    Validate standalone shapes, frame coverage, labels, and source-pixel bounds.
    """
    frames = boxes = 0
    context = ET.iterparse(path, events=("start", "end"))
    _, root = next(context)
    if root.tag != "annotations":
        raise ValueError("Expected a native CVAT annotations document")
    for event, element in context:
        if event != "end":
            continue
        if element.tag == "track" or "track_id" in element.attrib:
            raise ValueError("Object tracks are not allowed")
        if element.tag == "image":
            expected = {
                "id": str(frames),
                "name": f"frame_{frames:06d}.png",
                "width": str(task["width"]),
                "height": str(task["height"]),
            }
            if element.attrib != expected:
                raise ValueError(f"Incorrect XML frame mapping at {frames}")
            for box in element:
                values = [
                    float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")
                ]
                if (
                    box.tag != "box"
                    or box.get("label") != task["label_name"]
                    or not all(math.isfinite(value) for value in values)
                    or not 0 <= values[0] < values[2] <= task["width"]
                    or not 0 <= values[1] < values[3] <= task["height"]
                ):
                    raise ValueError(f"Invalid XML box at frame {frames}")
                boxes += 1
            frames += 1
            root.clear()
    if frames != frame_count:
        raise ValueError(f"XML has {frames} frames; expected {frame_count}")
    return {"frames": frames, "boxes": boxes}


def export_cvat_xml(
    detections_path: Path,
    task: dict,
    output_path: Path,
    *,
    frame_count: int,
    confidence_threshold: float,
    prediction_threshold: float,
) -> dict:
    """
    Atomically publish complete XML from saved records without another model call.
    """
    if not 0 <= prediction_threshold <= confidence_threshold <= 1:
        raise ValueError("A lower threshold requires new predictions")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".xml.partial")
    stats = {"frames": 0, "boxes": 0, "clipped_boxes": 0, "rejected_boxes": 0}
    meta = ET.Element("meta")
    task_meta = ET.SubElement(meta, "task")
    for key, value in {
        "id": task["id"],
        "name": task["name"],
        "size": frame_count,
        "mode": "interpolation",
        "start_frame": 0,
        "stop_frame": frame_count - 1,
        "frame_filter": "step=1",
    }.items():
        ET.SubElement(task_meta, key).text = str(value)
    size = ET.SubElement(task_meta, "original_size")
    for key in ("width", "height"):
        ET.SubElement(size, key).text = str(task[key])
    label = ET.SubElement(ET.SubElement(task_meta, "labels"), "label")
    ET.SubElement(label, "name").text = task["label_name"]
    ET.SubElement(label, "type").text = "rectangle"
    ET.SubElement(label, "attributes")
    with partial.open("x", encoding="utf-8") as stream:
        stream.write('<?xml version="1.0" encoding="utf-8"?>\n')
        stream.write("<annotations>\n<version>1.1</version>\n")
        stream.write(ET.tostring(meta, encoding="unicode") + "\n")
        with Path(detections_path).open(encoding="utf-8") as records:
            for line in records:
                record = json.loads(line)
                if record["frame_index"] != stats["frames"]:
                    raise ValueError(
                        "Detection frame indices must be consecutive from zero"
                    )
                boxes, clipped, rejected = _boxes(record, task, confidence_threshold)
                image = ET.Element(
                    "image",
                    {
                        "id": str(stats["frames"]),
                        "name": f"frame_{stats['frames']:06d}.png",
                        "width": str(task["width"]),
                        "height": str(task["height"]),
                    },
                )
                for box, _ in boxes:
                    ET.SubElement(
                        image,
                        "box",
                        {
                            "label": task["label_name"],
                            "occluded": "0",
                            "z_order": "0",
                            **dict(
                                zip(
                                    ("xtl", "ytl", "xbr", "ybr"),
                                    map(str, box),
                                    strict=True,
                                )
                            ),
                        },
                    )
                stream.write(ET.tostring(image, encoding="unicode") + "\n")
                stats["frames"] += 1
                stats["boxes"] += len(boxes)
                stats["clipped_boxes"] += clipped
                stats["rejected_boxes"] += rejected
        stream.write("</annotations>\n")
    validate_cvat_xml(partial, task, frame_count)
    partial.rename(output_path)
    return stats


def _save_manifest(output_dir: Path, manifest: dict) -> None:
    """
    Update execution provenance and the task-level review table.
    """
    write_json(output_dir / "manifest.json", manifest, allow_nan=False)
    fields = (
        "task_id",
        "generation_status",
        "processed_frames",
        "boxes",
        "frames_without_predictions",
        "duration_s",
        "xml_path",
        "import_decision",
        "would_replace_existing",
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest["tasks"])


def run_preannotation(
    model: Any,
    snapshot: dict,
    video_dir: Path,
    checkpoint_metadata: dict,
    *,
    confidence_threshold: float = 0.25,
    category_id: int = 1,
    output_root: Path = OUTPUT_ROOT,
    max_frames: int | None = None,
    show_progress: bool = True,
) -> Path:
    """
    Stream each configured video into local XML and logs without CVAT mutations.

    Bounded runs always use a samples directory and never claim full coverage.
    Existing CVAT annotations are counted for review, not copied or overwritten.
    """
    import torch

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between zero and one")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("max_frames must be a positive integer or None")
    if list(model.class_names) != ["basketball"]:
        raise ValueError("Expected one basketball foreground class")
    mapping = {task["id"]: task["source_name"] for task in snapshot["tasks"]}
    video_info = validate_inputs(snapshot, video_dir, mapping)
    checkpoint = Path(checkpoint_metadata["checkpoint"]).resolve()
    digest = file_digest(checkpoint)
    if digest != checkpoint_metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest differs from the loaded model metadata")
    base = Path(output_root).resolve() / "rfdetr" / "cvat_preannotation"
    base.mkdir(parents=True, exist_ok=True)
    prefix = "sample_" if max_frames is not None else "full_"
    prefix += datetime.now(UTC).strftime("%Y%m%dT%H%M%S_")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    coverage = "sample" if max_frames is not None else "full"
    artifact_dir = "samples" if max_frames is not None else "annotations"
    for directory in ("detections", "previews"):
        (output / directory).mkdir()
    metadata = dict(checkpoint_metadata)
    for key in ("checkpoint", "source_checkpoint"):
        if key in metadata:
            metadata[key] = _portable(metadata[key])
    manifest = {
        "schema_version": 1,
        "created_at": _now(),
        "status": "running",
        "coverage": coverage,
        "max_frames": max_frames,
        "confidence_threshold": confidence_threshold,
        "device": str(model.model.device),
        "checkpoint": metadata,
        "versions": {
            name: version(name) for name in ("rfdetr", "torch", "supervision")
        },
        "opencv": cv2.__version__,
        "snapshot_path": "cvat_metadata.json",
        "tasks": [],
    }
    write_json(output / "cvat_metadata.json", snapshot, allow_nan=False)
    for task in snapshot["tasks"]:
        task_id = task["id"]
        manifest["tasks"].append(
            {
                "task_id": task_id,
                "task_name": task["name"],
                "task_url": f"{snapshot['base_url']}/tasks/{task_id}",
                "project_id": snapshot["project_id"],
                "subset": task["subset"],
                "source_name": task["source_name"],
                "generation_status": "pending",
                "xml_path": None,
                "detections_path": f"detections/task_{task_id}.jsonl",
                "import_decision": "pending",
                "would_replace_existing": any(task["annotation_counts"].values()),
                "existing_annotation_counts": task["annotation_counts"],
                "previews": [],
            }
        )
    _save_manifest(output, manifest)
    for task, info, result in zip(
        snapshot["tasks"], video_info, manifest["tasks"], strict=True
    ):
        task_id = task["id"]
        video = Path(video_dir) / task["source_name"]
        total = task["size"] if max_frames is None else min(task["size"], max_frames)
        processed = empty = 0
        result.update(
            {
                "generation_status": "running",
                "video_path": _portable(video),
                "video_sha256": file_digest(video),
                "source": info,
                "frame_mapping": {"start": 0, "stop_inclusive": total - 1, "step": 1},
            }
        )
        _save_manifest(output, manifest)
        capture = cv2.VideoCapture(str(video))
        started = last_progress = time.perf_counter()
        seen_empty = seen_detection = False
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open {video}")
            with (output / result["detections_path"]).open(
                "x", encoding="utf-8"
            ) as stream:
                while max_frames is None or processed < total:
                    readable, frame = capture.read()
                    if not readable:
                        break
                    if processed >= total:
                        raise ValueError("Decoded more frames than the CVAT task")
                    if frame.shape[:2] != (task["height"], task["width"]):
                        raise ValueError("Decoded frame dimensions changed")
                    with torch.inference_mode():
                        detections = model.predict(
                            frame[:, :, ::-1],
                            threshold=confidence_threshold,
                            include_source_image=False,
                        )
                    detections = detections[
                        (detections.class_id == 0)
                        & (detections.confidence >= confidence_threshold)
                    ]
                    record = _frame_record(
                        detections, processed, info["fps"], category_id, "basketball"
                    )
                    boxes, _, _ = _boxes(record, task, confidence_threshold)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    preview = (
                        processed in (0, total // 2, total - 1)
                        or (not boxes and not seen_empty)
                        or (boxes and not seen_detection)
                    )
                    empty += not bool(boxes)
                    seen_empty |= not bool(boxes)
                    seen_detection |= bool(boxes)
                    if preview:
                        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        draw = ImageDraw.Draw(image)
                        for box, score in boxes:
                            draw.rectangle(box, outline="#00ff90", width=3)
                            draw.text(
                                (box[0], box[1]),
                                f"{score:.2f}",
                                fill="#00ff90",
                                stroke_width=1,
                                stroke_fill="black",
                            )
                        image.thumbnail((960, 540))
                        preview_path = (
                            f"previews/task_{task_id}_frame_{processed:06d}.jpg"
                        )
                        image.save(output / preview_path)
                        result["previews"].append(preview_path)
                    processed += 1
                    if show_progress and time.perf_counter() - last_progress >= 15:
                        print(
                            f"Task {task_id}: {processed:,}/{total:,} frames",
                            flush=True,
                        )
                        last_progress = time.perf_counter()
            if processed != total:
                raise ValueError(f"Decoded {processed} frames; expected {total}")
            xml_path = Path(artifact_dir) / f"task_{task_id}_{video.stem}.xml"
            stats = export_cvat_xml(
                output / result["detections_path"],
                task,
                output / xml_path,
                frame_count=total,
                confidence_threshold=confidence_threshold,
                prediction_threshold=confidence_threshold,
            )
            result.update(stats)
            result.update(
                {
                    "xml_path": xml_path.as_posix(),
                    "xml_sha256": file_digest(output / xml_path),
                    "generation_status": "sample_completed"
                    if max_frames
                    else "completed",
                    "validation_status": "xml_validated",
                }
            )
        except Exception as error:
            result.update({"generation_status": "failed", "error": str(error)})
            manifest["status"] = "failed"
            raise RuntimeError(
                f"Task {task_id} failed at frame {processed}; artifacts: {output}"
            ) from error
        finally:
            capture.release()
            result.update(
                {
                    "processed_frames": processed,
                    "frames_without_predictions": empty,
                    "duration_s": time.perf_counter() - started,
                }
            )
            _save_manifest(output, manifest)
        if show_progress:
            print(
                f"Task {task_id}: {processed:,} frames, {result['boxes']:,} boxes",
                flush=True,
            )
    manifest["status"] = "sample_completed" if max_frames else "completed"
    _save_manifest(output, manifest)
    return output


def regenerate_annotations(execution_dir: Path, confidence_threshold: float) -> Path:
    """
    Re-export all completed logs at the same or a higher threshold without a model.
    """
    execution_dir = Path(execution_dir).expanduser().resolve()
    manifest = read_json(execution_dir / "manifest.json")
    original_threshold = manifest["confidence_threshold"]
    if not 0 <= original_threshold <= confidence_threshold <= 1:
        raise ValueError("A lower threshold requires new predictions")
    if manifest["status"] not in ("completed", "sample_completed"):
        raise ValueError("Regeneration requires a complete execution")
    snapshot = read_json(execution_dir / manifest["snapshot_path"])
    base = execution_dir / "reexports"
    base.mkdir(exist_ok=True)
    output = Path(
        tempfile.mkdtemp(prefix=f"{manifest['coverage']}_threshold_", dir=base)
    )
    files = []
    for task, result in zip(snapshot["tasks"], manifest["tasks"], strict=True):
        name = Path(result["xml_path"]).name
        stats = export_cvat_xml(
            execution_dir / result["detections_path"],
            task,
            output / name,
            frame_count=result["processed_frames"],
            confidence_threshold=confidence_threshold,
            prediction_threshold=original_threshold,
        )
        files.append(
            {
                "task_id": task["id"],
                "xml_path": name,
                **stats,
                "import_decision": "pending",
                **{
                    key: result[key]
                    for key in (
                        "task_url",
                        "source_name",
                        "would_replace_existing",
                        "existing_annotation_counts",
                    )
                },
            }
        )
    write_json(
        output / "manifest.json",
        {
            "source_execution": _portable(execution_dir),
            "created_at": _now(),
            "confidence_threshold": confidence_threshold,
            "coverage": manifest["coverage"],
            "tasks": files,
        },
        allow_nan=False,
    )
    return output
