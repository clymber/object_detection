#!/usr/bin/env python3
"""
Read video-frame annotations and export real COCO images using Python and FFmpeg.

This module uses only the Python standard library. An identical copy is shipped
as export_coco_dataset.py beside a video dataset's videos/ and version folders.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

VIDEO_ANNOTATION_FORMAT = "coco-video-1.0"
SPLITS = ("train", "val", "test")


def _read_json(path: Path) -> dict:
    """
    Read an annotation object without importing repository-specific helpers.
    """
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return result


def _write_json(path: Path, value: dict) -> None:
    """
    Write portable JSON, refusing nonfinite values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _integer(value: object, label: str, minimum: int = 0) -> int:
    """
    Require actual integers for IDs, dimensions, and zero-based frame indices.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _unique_records(records: object, key: str, label: str) -> dict:
    """
    Index records while rejecting missing or repeated identities.
    """
    if not isinstance(records, list):
        raise TypeError(f"{label} must be an array")
    result = {}
    for record in records:
        if not isinstance(record, dict) or key not in record:
            raise ValueError(f"{label} entries require {key}")
        identity = record[key]
        if not isinstance(identity, (str, int)) or isinstance(identity, bool):
            raise TypeError(f"Invalid {label} identity")
        if identity in result:
            raise ValueError(f"Duplicate {label} identity: {identity}")
        result[identity] = record
    return result


def _find_ffmpeg(configured: str | Path | None) -> str:
    """
    Locate FFmpeg without requiring a particular Python environment.
    """
    candidates = (
        [str(configured)]
        if configured
        else [str(Path(sys.executable).parent / "ffmpeg"), "ffmpeg"]
    )
    if configured is None and sys.platform == "darwin":
        candidates += ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    for candidate in candidates:
        if executable := shutil.which(candidate):
            return executable
    raise FileNotFoundError(
        "FFmpeg is required; install it or pass --ffmpeg /path/to/ffmpeg"
    )


def _frame_selection(indices: list[int]) -> str:
    """
    Select sorted frame indices with a binary search over consecutive ranges.
    """
    if not indices:
        return "select=0"
    ranges = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], index)
        else:
            ranges.append((index, index))

    def expression(start: int, stop: int) -> str:
        """
        Evaluate only the half of the ranges that can contain the current frame.
        """
        if stop - start == 1:
            first, last = ranges[start]
            if first == last:
                return f"eq(n\\,{first})"
            return f"between(n\\,{first}\\,{last})"
        middle = (start + stop) // 2
        return (
            f"if(lt(n\\,{ranges[middle][0]})\\,"
            f"{expression(start, middle)}\\,{expression(middle, stop)})"
        )

    return "select=" + expression(0, len(ranges))


def _run_ffmpeg(
    command: list[str], error_path: Path, video_id: str, total: int
) -> tuple[int, str]:
    """
    Stream frame progress, capture errors, and stop the child when interrupted.
    """
    with error_path.open("w+", encoding="utf-8") as errors:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True
        ) as process:
            try:
                for line in process.stdout:
                    if line.startswith("frame="):
                        count = int(line.partition("=")[2])
                        print(
                            f"  {video_id}: {count:,}/{total:,} frames "
                            f"({100 * count / total:.1f}%)",
                            flush=True,
                        )
                returncode = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        errors.seek(0)
        return returncode, errors.read()


class VideoDataset:
    """
    Read a self-contained video dataset and derive standard COCO image datasets.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        ffmpeg: str | Path | None = None,
        threads: int = 2,
        png_compression: int = 1,
    ) -> None:
        """
        Store the archive root without creating files or contacting CVAT.
        """
        self.root = Path(root).expanduser().resolve()
        self.ffmpeg = ffmpeg
        self.threads = _integer(threads, "FFmpeg threads", minimum=1)
        self.png_compression = _integer(png_compression, "PNG compression")
        if self.png_compression > 9:
            raise ValueError("PNG compression must be between 0 and 9")

    @property
    def versions(self) -> tuple[str, ...]:
        """
        List available annotation versions in numerical order.
        """
        versions = [
            path.name[1:]
            for path in self.root.glob("v*")
            if path.is_dir() and re.fullmatch(r"v\d+\.\d+\.\d+", path.name)
        ]
        return tuple(
            sorted(versions, key=lambda value: tuple(map(int, value.split("."))))
        )

    def _version_path(self, version: str | None) -> Path:
        """
        Resolve an explicit version or the latest numerically ordered release.
        """
        if version is None:
            versions = self.versions
            if not versions:
                raise FileNotFoundError(
                    f"No annotation versions found in: {self.root}"
                )
            version = versions[-1]
        if not isinstance(version, str) or not re.fullmatch(
            r"v?\d+\.\d+\.\d+", version
        ):
            raise ValueError('Use a version string such as "0.0.1"')
        path = self.root / (version if version.startswith("v") else "v" + version)
        if not path.is_dir():
            raise FileNotFoundError(f"Video dataset version not found: {path}")
        return path

    def _video_path(self, filepath: str) -> Path:
        """
        Resolve a portable video filepath relative to this dataset's root.
        """
        if not isinstance(filepath, str) or not filepath or "\\" in filepath:
            raise ValueError("Video filepath must be a relative POSIX path")
        relative = PurePosixPath(filepath)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Video filepath must remain inside the dataset root")
        path = (self.root / Path(*relative.parts)).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Video filepath escapes the dataset root")
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        return path

    def _load(self, version: str) -> dict[str, dict]:
        """
        Validate media references, frame selections, dimensions, and COCO box links.
        """
        directory = self._version_path(version)
        result, used_videos = {}, set()
        categories = None
        for split in SPLITS:
            path = directory / "annotations/coco" / f"instances_{split}.json"
            data = _read_json(path)
            videos = _unique_records(data.get("videos"), "video_id", "videos")
            images = _unique_records(data.get("images"), "id", "images")
            boxes = _unique_records(data.get("annotations"), "id", "annotations")
            classes = _unique_records(data.get("categories"), "id", "categories")
            info = data.get("info", {})
            if not isinstance(info, dict):
                raise TypeError("info must be an object")
            if (
                info.get("frame_index_base", 0) != 0
                or info.get("video_filepath_base", "dataset_root") != "dataset_root"
            ):
                raise ValueError(
                    "Use zero-based frame indices and dataset-root video filepaths"
                )
            if categories is None:
                categories = data["categories"]
            elif categories != data["categories"]:
                raise ValueError("Category definitions differ between splits")
            for category_id, category in classes.items():
                _integer(category_id, "Category ID")
                if (
                    not isinstance(category.get("name"), str)
                    or not category["name"].strip()
                ):
                    raise ValueError("Categories require nonempty names")
            for video_id, video in videos.items():
                if not isinstance(video_id, str) or not re.fullmatch(
                    r"[A-Za-z0-9_-]+", video_id
                ):
                    raise ValueError("video_id must be a filesystem-safe string")
                if video_id in used_videos:
                    raise ValueError(f"Video occurs in more than one split: {video_id}")
                used_videos.add(video_id)
                self._video_path(video.get("filepath"))
                for key in ("width", "height"):
                    _integer(video.get(key), f"Video {key}", 1)
            seen_frames = set()
            for image_id, image in images.items():
                _integer(image_id, "Image ID")
                if image.get("video_id") not in videos:
                    raise ValueError("Image references an unknown video_id")
                index = _integer(image.get("frame_index"), "frame_index")
                key = (image["video_id"], index)
                if key in seen_frames:
                    raise ValueError("Duplicate video/frame_index pair")
                seen_frames.add(key)
                tags = image.get("frame_tags", [])
                if not isinstance(tags, list) or not all(
                    isinstance(tag, str) for tag in tags
                ):
                    raise ValueError("frame_tags must be an array of strings")
            for annotation_id, box in boxes.items():
                _integer(annotation_id, "Annotation ID")
                _integer(box.get("image_id"), "Annotation image_id")
                _integer(box.get("category_id"), "Annotation category_id")
                if (
                    box.get("image_id") not in images
                    or box.get("category_id") not in classes
                ):
                    raise ValueError(
                        "Annotation references an unknown image or category"
                    )
                coordinates = box.get("bbox")
                if (
                    not isinstance(coordinates, list)
                    or len(coordinates) != 4
                    or not all(
                        type(value) in (int, float) and math.isfinite(value)
                        for value in coordinates
                    )
                ):
                    raise ValueError("Bounding boxes require four finite numbers")
                x, y, width, height = coordinates
                video = videos[images[box["image_id"]]["video_id"]]
                if not (
                    0 <= x < x + width <= video["width"]
                    and 0 <= y < y + height <= video["height"]
                ):
                    raise ValueError("Bounding box falls outside its video dimensions")
            result[split] = data
        return result

    def summary(self, version: str | None = None) -> dict:
        """
        Summarize selected frames without decoding, using the latest version by default.
        """
        version = self._version_path(version).name[1:]
        splits = {}
        for split, data in self._load(version).items():
            positive = {box["image_id"] for box in data["annotations"]}
            splits[split] = {
                "videos": len(data["videos"]),
                "images": len(data["images"]),
                "annotations": len(data["annotations"]),
                "backgrounds": sum(
                    image["id"] not in positive for image in data["images"]
                ),
            }
        return {"dataset": self.root.name, "version": version, "splits": splits}

    def _extract(
        self, executable: str, video: dict, images: list[dict], target: Path
    ) -> None:
        """
        Decode once and select exact zero-based frames without FPS-based seeking.
        """
        wanted = sorted(images, key=lambda image: image["frame_index"])
        with tempfile.TemporaryDirectory(prefix=".decode_", dir=target) as temporary:
            directory = Path(temporary)
            expression = _frame_selection([image["frame_index"] for image in wanted])
            script = directory / "selection.txt"
            script.write_text(expression, encoding="utf-8")
            command = [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-nostats",
                "-stats_period",
                "5",
                "-progress",
                "pipe:1",
                "-filter_threads",
                "1",
                "-noautorotate",
                "-threads",
                str(self.threads),
                "-i",
                str(self._video_path(video["filepath"])),
                "-map",
                "0:v:0",
                "-/filter:v",
                str(script),
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(len(wanted)),
                "-start_number",
                "0",
                "-threads",
                str(self.threads),
                "-compression_level",
                str(self.png_compression),
                str(directory / "%09d.png"),
            ]
            returncode, stderr = _run_ffmpeg(
                command, directory / "ffmpeg.log", video["video_id"], len(wanted)
            )
            if returncode and "Unrecognized option '/filter:v'" in stderr:
                command[command.index("-/filter:v")] = "-filter_script:v"
                returncode, stderr = _run_ffmpeg(
                    command, directory / "ffmpeg.log", video["video_id"], len(wanted)
                )
            if returncode:
                detail = "\n".join(line[:500] for line in stderr.splitlines())
                raise RuntimeError(
                    f"FFmpeg failed for {video['video_id']}: {detail[-2000:]}"
                )
            decoded = sorted(directory.glob("*.png"))
            if len(decoded) != len(wanted):
                raise ValueError(
                    f"Missing requested frames in {video['video_id']}: expected {len(wanted)}, decoded {len(decoded)}"
                )
            output = target / video["video_id"]
            output.mkdir()
            for image, path in zip(wanted, decoded):
                with path.open("rb") as stream:
                    header = stream.read(24)
                if header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 24:
                    raise ValueError("FFmpeg did not produce a PNG image")
                if struct.unpack(">II", header[16:24]) != (
                    video["width"],
                    video["height"],
                ):
                    raise ValueError(
                        "Decoded image dimensions differ from video metadata"
                    )
                path.rename(output / f"frame_{image['frame_index']:06d}.png")

    def export_coco_dataset(
        self, dst_path: str | Path, version: str | None = None
    ) -> Path:
        """
        Extract all listed frames into a new COCO root, refusing existing destinations.

        The destination contains annotations/instances_<split>.json and
        images/<split>/<video_id>/frame_<index>.png. COCO file_name is relative
        to images/<split>/. Frame tags and video provenance remain in a sidecar.
        Omit version to select the latest available annotation release.
        """
        requested = Path(dst_path).expanduser()
        if requested.exists() or requested.is_symlink():
            raise FileExistsError(
                f"Refusing to overwrite COCO destination: {requested}"
            )
        destination = requested.resolve()
        source = self._version_path(version)
        if destination.is_relative_to(source):
            raise ValueError(
                "COCO destination must be outside the source annotation version"
            )
        splits = self._load(source.name[1:])
        executable = (
            _find_ffmpeg(self.ffmpeg)
            if any(data["images"] for data in splits.values())
            else ""
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}_", dir=destination.parent
        ) as temporary:
            stage = Path(temporary) / "coco"
            stage.mkdir()
            provenance, sources = [], {}
            for split, data in splits.items():
                directory = stage / "images" / split
                directory.mkdir(parents=True)
                by_video = defaultdict(list)
                videos = {video["video_id"]: video for video in data["videos"]}
                for image in data["images"]:
                    by_video[image["video_id"]].append(image)
                for video_id, images in by_video.items():
                    print(
                        f"Extracting {len(images)} frames: "
                        f"{videos[video_id]['filepath']} "
                        f"(threads={self.threads}, PNG compression={self.png_compression})",
                        flush=True,
                    )
                    self._extract(executable, videos[video_id], images, directory)
                coco = {
                    key: copy.deepcopy(data.get(key, []))
                    for key in ("annotations", "categories", "licenses")
                }
                coco["info"] = copy.deepcopy(data.get("info", {}))
                for key in (
                    "video_annotation_format",
                    "video_filepath_base",
                    "frame_index_base",
                ):
                    coco["info"].pop(key, None)
                coco["images"] = []
                for image in data["images"]:
                    video = videos[image["video_id"]]
                    coco["images"].append(
                        {
                            "id": image["id"],
                            "width": video["width"],
                            "height": video["height"],
                            "file_name": f"{image['video_id']}/frame_{image['frame_index']:06d}.png",
                        }
                    )
                    provenance.append(
                        {
                            "split": split,
                            "image_id": image["id"],
                            "video_id": image["video_id"],
                            "source_video_filepath": video["filepath"],
                            "frame_index": image["frame_index"],
                            "frame_tags": image.get("frame_tags", []),
                        }
                    )
                _write_json(stage / "annotations" / f"instances_{split}.json", coco)
                path = source / "annotations/coco" / f"instances_{split}.json"
                sources[split] = hashlib.sha256(path.read_bytes()).hexdigest()
            _write_json(
                stage / "metadata/video_frames.json",
                {
                    "source_dataset": self.root.name,
                    "source_version": source.name,
                    "frame_index_base": 0,
                    "source_annotation_sha256": sources,
                    "frames": provenance,
                },
            )
            (stage / "README.md").write_text(
                f"# COCO images from {self.root.name} {source.name}\n\n"
                "## Contents\n\n"
                "All frames listed in the source annotation version were extracted,\n"
                "including frames without boxes. Unlisted frames were excluded.\n\n"
                "## Usage\n\n"
                "Load `annotations/instances_<split>.json` with `images/<split>/`\n"
                "as its image root; `images[].file_name` is relative to that root.\n\n"
                "## Source metadata\n\n"
                "`metadata/video_frames.json` preserves source tags, video paths,\n"
                "and zero-based frame indices. Video paths refer to the original\n"
                "dataset; the exported images can be used independently.\n",
                encoding="utf-8",
            )
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to overwrite COCO destination: {destination}"
                )
            stage.rename(destination)
        return destination


def write_standalone_exporter(dataset_root: str | Path) -> Path:
    """
    Ship this exact implementation as one self-contained Python script.
    """
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "export_coco_dataset.py"
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(Path(__file__).read_bytes())
    try:
        temporary.chmod(0o755)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    """
    Export a handed-over archive without importing CVAT or repository packages.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--dst", type=Path, required=True, help="New COCO output directory"
    )
    parser.add_argument(
        "--version",
        help="Annotation version, e.g. 0.0.1 (default: latest available)",
    )
    parser.add_argument(
        "--ffmpeg", help="FFmpeg executable; discovered automatically by default"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Decoder and encoder thread limit (default: 2; use 1 for less CPU load)",
    )
    parser.add_argument(
        "--png-compression",
        type=int,
        default=1,
        help="Lossless PNG compression, 0-9 (default: 1; higher uses more CPU)",
    )
    args = parser.parse_args()
    try:
        result = VideoDataset(
            args.dataset_root,
            ffmpeg=args.ffmpeg,
            threads=args.threads,
            png_compression=args.png_compression,
        ).export_coco_dataset(args.dst, args.version)
    except KeyboardInterrupt:
        parser.exit(130, "Export cancelled.\n")
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(f"COCO dataset: {result}")


if __name__ == "__main__":
    main()
