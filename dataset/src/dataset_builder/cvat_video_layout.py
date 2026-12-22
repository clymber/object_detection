"""
Share immutable video media across versioned CVAT annotation releases.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json

SPLITS = ("train", "val", "test")


def next_dataset_version(dataset_root: Path) -> str:
    """
    Suggest the next patch release without creating or modifying any version.
    """
    versions = []
    root = Path(dataset_root)
    if root.is_dir():
        for path in root.iterdir():
            match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", path.name)
            if path.is_dir() and match:
                versions.append(tuple(int(part) for part in match.groups()))
    if not versions:
        return "0.0.1"
    major, minor, patch = max(versions)
    return f"{major}.{minor}.{patch + 1}"


def video_id_for_task(project_id: int, task_id: int) -> str:
    """
    Derive the dataset video identity from positive CVAT project and task numbers.
    """
    if any(type(value) is not int or value <= 0 for value in (project_id, task_id)):
        raise ValueError("CVAT project and task IDs must be positive integers")
    return f"project_{project_id}_task_{task_id}"


def cache_shared_video(
    source: Path, dataset_root: Path, split: str, digest: str
) -> tuple[Path, bool]:
    """
    Copy media once, reusing its stored path independently of version split changes.
    """
    source, dataset_root = Path(source), Path(dataset_root)
    if split not in SPLITS or source.suffix.casefold() != ".mp4":
        raise ValueError("Shared media requires an MP4 and a train/val/test split")
    relative = Path("videos") / split / source.name
    destination = dataset_root / relative
    existing = [
        dataset_root / "videos" / storage_split / source.name
        for storage_split in SPLITS
        if (dataset_root / "videos" / storage_split / source.name).exists()
    ]
    if existing:
        for path in existing:
            if file_digest(path) != digest:
                raise ValueError(f"Shared video content changed: {source.name}")
        stored = destination if destination in existing else existing[0]
        return stored.relative_to(dataset_root), False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copy2(source, temporary)
        if file_digest(temporary) != digest:
            raise ValueError(f"Video changed while copying: {source.name}")
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return relative, True


def version_summary(manifest: dict) -> str:
    """
    Summarize per-split coverage without repeating media paths or shared guidance.
    """
    lines = [
        "| Split | Annotated frames | Total frames | Percentage |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        videos = [video for video in manifest["videos"] if video["split"] == split]
        annotated = sum(
            video["frame_mapping"]["annotated_frame_count"] for video in videos
        )
        total = sum(video["source_frame_count"] for video in videos)
        percentage = f"{100 * annotated / total:.2f}%" if total else "—"
        lines.append(f"| {split.title()} | {annotated:,} | {total:,} | {percentage} |")
    return "\n".join(lines)


def write_dataset_readme(dataset_root: Path) -> None:
    """
    Write shared guidance to README.md and version details to UPDATE.md.
    """
    dataset_root = Path(dataset_root)
    versions = sorted(
        (
            directory
            for directory in dataset_root.iterdir()
            if directory.is_dir() and re.fullmatch(r"v\d+\.\d+\.\d+", directory.name)
        ),
        key=lambda path: tuple(int(part) for part in path.name[1:].split(".")),
    )
    manifests = [read_json(path / "metadata/manifest.json") for path in versions]
    common_rule = manifests[0].get("selection_rule") if manifests else None
    if any(manifest.get("selection_rule") != common_rule for manifest in manifests):
        common_rule = None
    lines = [
        f"# {dataset_root.name}",
        "",
        "Versioned CVAT annotations with original MP4s stored once in `videos/`.",
        "",
        "See [UPDATE.md](UPDATE.md) for version coverage and selection rules.",
        "",
        "## Layout and splits",
        "",
        "```text",
        f"{dataset_root.name}/",
        "├── README.md                          # shared dataset guide",
        "├── UPDATE.md                          # version history and coverage",
        "├── export_coco_dataset.py              # standalone image exporter",
        "├── videos/                            # shared media",
        "│   ├── train/",
        "│   │   └── *.mp4",
        "│   ├── val/",
        "│   │   └── *.mp4",
        "│   └── test/",
        "│       └── *.mp4",
        "└── v<version>/",
        "    ├── annotations/",
        "    │   ├── coco/",
        "    │   │   └── instances_<split>.json",
        "    │   └── cvat/",
        "    │       └── <split>/",
        "    │           └── <video_id>/",
        "    │               └── annotations.xml",
        "    └── metadata/",
        "        ├── manifest.json              # sources, checksums, frame indices",
        "        ├── reviewed_frames.json       # selected tags and attributes",
        "        └── splits.json                # split membership and media paths",
        "```",
        "",
        "Each `metadata/splits.json` maps `train`, `val`, and `test` to arrays of",
        "`{\"video_id\": \"project_2_task_6\", \"filepath\": \"videos/train/clip.mp4\"}`.",
        "IDs use `project_<project_id>_task_<task_id>` from CVAT; `filepath` is",
        "relative to this dataset root. CVAT's `Validation` split becomes `val`.",
        "",
        "Storage folders reflect initial placement. Later versions can change split",
        "membership while reusing the same media path. Shared video bytes and previous",
        "annotations remain unchanged; new media is copied only when first needed.",
        "Manifest paths are relative to their version folder, so `video_path` uses",
        "`../videos/...`. Keep the entire dataset directory together when sharing it.",
        "",
        "## Annotations",
        "",
        "Versions contain independent selections; earlier annotations are not merged.",
        "Only indices in `frame_mapping.selected_frames` are annotated, including",
        "frames with zero boxes. Unlisted frames are not reviewed negatives.",
        "",
        "COCO annotation files use the custom `coco-video-1.0` schema:",
        "",
        "- `videos`: `video_id`, dataset-root-relative `filepath`, `width`, `height`.",
        "- `images`: `id`, `video_id`, zero-based `frame_index`, `frame_tags`.",
        "- `annotations`: boxes linked by `image_id`, in COCO pixel `(x, y, w, h)`.",
        "- `categories`: object classes, independent of annotation filenames.",
        "",
        "Images are extracted on request. Native CVAT XML retains selected boxes and",
        "tags for re-import with matching labels; tracks are expanded into independent",
        "frame boxes before filtering. Annotation imports are a separate step.",
    ]
    lines.extend(
        [
            "",
            "## Export COCO images",
            "",
            "Requires Python 3.9+ and FFmpeg 5+; no CVAT or third-party Python packages.",
            "",
            "Omit `--version` to select the latest available version, ordered numerically:",
            "",
            "```bash",
            "python3 export_coco_dataset.py --dst /path/to/new/coco",
            "```",
            "",
            "To select a specific release, add `--version VERSION` from `UPDATE.md`.",
            "",
            "The exporter uses 2 decoder/encoder threads, one filter thread, and",
            "PNG compression level 1. Use `--threads 1` for less CPU load.",
            "`--png-compression 0` uses still less compression; higher levels (up to 9)",
            "trade more CPU time for smaller files. All levels preserve exact pixels.",
            "Progress reports the extracted frame count about every five seconds.",
            "",
            "Use the script's full path to run elsewhere; pass `--ffmpeg /path/to/ffmpeg`",
            "if needed. The script also exposes `VideoDataset` for Python callers.",
            "It extracts every listed frame, including zero-box frames, and refuses",
            "existing destinations.",
            "",
            "Output: `annotations/instances_<split>.json` and",
            "`images/<split>/<video_id>/frame_<index>.png`. Use `images/<split>/` as",
            "the COCO image root. `metadata/video_frames.json` preserves source tags,",
            "video paths, and zero-based frame indices.",
        ]
    )
    readme = "\n".join(lines).rstrip() + "\n"
    lines = [
        f"# {dataset_root.name} updates",
        "",
        "See [README.md](README.md) for dataset layout, annotation formats, and usage.",
        "",
        "## What's new",
        "",
        "Coverage counts only videos included in each version. Percentage is",
        "annotated frames divided by their total source frames, including zero-box",
        "frames in the annotated count. Split IDs and media paths are linked below.",
        "",
    ]
    if common_rule is not None:
        selection = json.dumps(common_rule, sort_keys=True)
        lines.extend(["Selection rule for all versions:", f"`{selection}`.", ""])
    for directory, manifest in reversed(list(zip(versions, manifests))):
        annotated = sum(
            video["frame_mapping"]["annotated_frame_count"]
            for video in manifest["videos"]
        )
        lines.extend(
            [
                f"### {directory.name}",
                "",
                f"{len(manifest['videos'])} videos; {annotated:,} annotated frames.",
                f"[Manifest]({directory.name}/metadata/manifest.json) ·",
                f"[Splits]({directory.name}/metadata/splits.json)",
                "",
            ]
        )
        if common_rule is None and manifest.get("selection_rule") is not None:
            selection = json.dumps(manifest["selection_rule"], sort_keys=True)
            lines.extend([f"Selection rule: `{selection}`.", ""])
        lines.extend([version_summary(manifest), ""])
    updates = "\n".join(lines).rstrip() + "\n"
    for filename, text in (("README.md", readme), ("UPDATE.md", updates)):
        destination = dataset_root / filename
        if destination.is_file() and destination.read_text(encoding="utf-8") == text:
            continue
        with tempfile.NamedTemporaryFile(
            mode="w", dir=dataset_root, encoding="utf-8", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        try:
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
