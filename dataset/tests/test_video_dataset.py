"""
Check exact decoded frames, standalone handover, and real COCO image exports.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from dataset_builder import Dataset, VideoDataset
from dataset_builder.video_dataset import _run_ffmpeg, write_standalone_exporter


@pytest.fixture
def video_archive(tmp_path: Path) -> tuple[Path, str, bytes]:
    """
    Create a four-frame MP4 with sparse annotations and a reviewed negative frame.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for real video decoding checks")
    root = tmp_path / "sports videos"
    video = root / "videos/test/clip with spaces.mp4"
    video.parent.mkdir(parents=True)
    pixels = b"".join(
        bytes(color) * (16 * 12)
        for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (80, 90, 100)]
    )
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x12",
            "-r",
            "5",
            "-i",
            "pipe:0",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            str(video),
        ],
        input=pixels,
        check=True,
        capture_output=True,
    )
    reference = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    ).stdout
    categories = [{"id": 7, "name": "ball", "supercategory": ""}]
    for split in ("train", "val", "test"):
        data = {
            "videos": [],
            "images": [],
            "annotations": [],
            "categories": categories,
            "info": {},
            "licenses": [],
        }
        if split == "test":
            data["videos"] = [
                {
                    "video_id": "video_001",
                    "filepath": "videos/test/clip with spaces.mp4",
                    "width": 16,
                    "height": 12,
                }
            ]
            data["images"] = [
                {
                    "id": index + 10,
                    "video_id": "video_001",
                    "frame_index": frame,
                    "frame_tags": tags,
                }
                for index, (frame, tags) in enumerate(
                    [
                        (0, ["reviewed"]),
                        (2, ["reviewed", "negative"]),
                        (3, ["reviewed", "corrected"]),
                    ]
                )
            ]
            data["annotations"] = [
                {
                    "id": 1,
                    "image_id": 10,
                    "category_id": 7,
                    "bbox": [1, 2, 4, 5],
                    "area": 20,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            ]
        path = root / "v0.0.1/annotations/coco" / f"instances_{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return root, ffmpeg, reference


@pytest.fixture
def versioned_video_archive(
    video_archive: tuple[Path, str, bytes],
) -> tuple[Path, str, bytes]:
    """
    Supply numerically ordered releases with distinct coverage in the latest version.
    """
    root, _, _ = video_archive
    for version in ("0.0.10", "0.0.9"):
        shutil.copytree(root / "v0.0.1", root / f"v{version}")
    path = root / "v0.0.10/annotations/coco/instances_test.json"
    data = json.loads(path.read_text())
    data["images"].pop()
    path.write_text(json.dumps(data))
    return video_archive


@pytest.mark.parametrize("version", [None, "0.0.1", "v0.0.1"])
def test_latest_version_is_the_default_and_explicit_versions_are_preserved(
    versioned_video_archive: tuple[Path, str, bytes],
    tmp_path: Path,
    version: str | None,
) -> None:
    """
    Use numeric release order for summaries and exports while honoring explicit choices.
    """
    root, ffmpeg, _ = versioned_video_archive
    dataset = VideoDataset(root, ffmpeg=ffmpeg)
    assert dataset.versions == ("0.0.1", "0.0.9", "0.0.10")
    expected = "0.0.10" if version is None else "0.0.1"
    count = 2 if version is None else 3
    options = {} if version is None else {"version": version}
    summary = dataset.summary(**options)
    assert summary["version"] == expected
    assert summary["splits"]["test"]["images"] == count
    output = dataset.export_coco_dataset(tmp_path / "coco", **options)
    metadata = json.loads((output / "metadata/video_frames.json").read_text())
    assert metadata["source_version"] == f"v{expected}"
    assert len(list(output.rglob("*.png"))) == count


def test_missing_versions_report_a_clear_error_without_creating_output(
    tmp_path: Path,
) -> None:
    """
    Refuse automatic version selection when there are no annotation releases.
    """
    dataset = VideoDataset(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="No annotation versions found"):
        dataset.summary()
    output = tmp_path / "coco"
    with pytest.raises(FileNotFoundError, match="No annotation versions found"):
        dataset.export_coco_dataset(output)
    assert not output.exists()


@pytest.mark.parametrize(
    "options",
    [
        {"threads": 0},
        {"threads": -1},
        {"threads": True},
        {"png_compression": -1},
        {"png_compression": 10},
        {"png_compression": 1.5},
    ],
)
def test_invalid_export_resource_settings_are_rejected(
    tmp_path: Path, options: dict
) -> None:
    """
    Reject unbounded threads and unsupported PNG compression before creating files.
    """
    with pytest.raises(ValueError):
        VideoDataset(tmp_path, **options)


def test_interrupted_export_stops_its_child_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Stop the running decoder when progress reading is interrupted by the user.
    """
    original_popen = subprocess.Popen
    children = []

    def interrupted_progress():
        """
        Interrupt after the first progress update while the child is still running.
        """
        yield "frame=1\n"
        raise KeyboardInterrupt

    def start_child(*args, **kwargs):
        """
        Start a real child and inject an interrupt into its progress stream.
        """
        child = original_popen(*args, **kwargs)
        child.stdout.close()
        child.stdout = interrupted_progress()
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", start_child)
    with pytest.raises(KeyboardInterrupt):
        _run_ffmpeg(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path / "stderr.log",
            "video_001",
            3,
        )
    assert len(children) == 1
    assert children[0].poll() is not None


def test_export_extracts_exact_sparse_frames_and_supports_existing_dataset_api(
    video_archive: tuple[Path, str, bytes],
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """
    Keep zero-box frames, actual pixels, IDs, and categories without extracting gaps.
    """
    root, ffmpeg, reference = video_archive
    dataset = VideoDataset(root, ffmpeg=ffmpeg)
    assert dataset.versions == ("0.0.1",)
    assert dataset.summary()["splits"]["test"] == {
        "videos": 1,
        "images": 3,
        "annotations": 1,
        "backgrounds": 2,
    }
    target = dataset.export_coco_dataset(tmp_path / "derived/coco", version="0.0.1")
    assert "video_001: 3/3 frames (100.0%)" in capsys.readouterr().out
    source = json.loads(
        (root / "v0.0.1/annotations/coco/instances_test.json").read_text()
    )
    coco = json.loads((target / "annotations/instances_test.json").read_text())
    assert "videos" not in coco
    assert coco["annotations"] == source["annotations"]
    assert coco["categories"] == source["categories"]
    assert len(list(target.rglob("*.png"))) == 3
    for record, frame in zip(coco["images"], (0, 2, 3), strict=True):
        assert set(record) == {"id", "file_name", "width", "height"}
        image = target / "images/test" / record["file_name"]
        with Image.open(image) as decoded:
            assert decoded.size == (16, 12)
            assert (
                decoded.convert("RGB").tobytes()
                == reference[frame * 576 : (frame + 1) * 576]
            )
    assert not (target / "images/test/video_001/frame_000001.png").exists()
    provenance = json.loads((target / "metadata/video_frames.json").read_text())
    assert provenance["frames"][1]["frame_tags"] == ["reviewed", "negative"]
    assert provenance["frames"][1]["frame_index"] == 2
    assert Dataset(target.parent).summary()["splits"]["test"] == {
        "images": 3,
        "annotations": 1,
        "backgrounds": 2,
    }
    with pytest.raises(FileExistsError, match="overwrite"):
        dataset.export_coco_dataset(target)


@pytest.mark.parametrize("launch", ["isolated_python", "direct"])
@pytest.mark.parametrize("version", [None, "0.0.1"])
def test_shipped_script_runs_after_relocation_with_isolated_python(
    versioned_video_archive: tuple[Path, str, bytes],
    tmp_path: Path,
    launch: str,
    version: str | None,
) -> None:
    """
    Run the handover file without repository imports, CVAT, or the original root.
    """
    root, ffmpeg, _ = versioned_video_archive
    write_standalone_exporter(root)
    assert (
        (root / "export_coco_dataset.py")
        .read_text()
        .startswith("#!/usr/bin/env python3\n")
    )
    assert os.access(root / "export_coco_dataset.py", os.X_OK)
    moved = tmp_path / "handover/moved dataset"
    moved.parent.mkdir()
    root.rename(moved)
    output = tmp_path / "standalone coco"
    command = [str(moved / "export_coco_dataset.py")]
    if launch == "isolated_python":
        command = [sys.executable, "-I", "-S", *command]
    if version is not None:
        command += ["--version", version]
    command += ["--threads", "1", "--png-compression", "0"]
    result = subprocess.run(
        [
            *command,
            "--dst",
            str(output),
            "--ffmpeg",
            ffmpeg,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(list(output.rglob("*.png"))) == (2 if version is None else 3)
    metadata = json.loads((output / "metadata/video_frames.json").read_text())
    assert metadata["source_version"] == ("v0.0.10" if version is None else "v0.0.1")
    data = json.loads((output / "annotations/instances_test.json").read_text())
    assert all(
        (output / "images/test" / image["file_name"]).is_file()
        for image in data["images"]
    )


@pytest.mark.parametrize("selection", ["sparse", "ranges"])
def test_large_selection_extracts_every_requested_frame(
    video_archive: tuple[Path, str, bytes], tmp_path: Path, selection: str
) -> None:
    """
    Preserve sparse targets and consecutive range boundaries at the original pixels.
    """
    root, ffmpeg, _ = video_archive
    video = root / "videos/test/clip with spaces.mp4"
    pixels = b"".join(
        bytes((index * 37 % 256, index * 73 % 256, index * 101 % 256)) * (16 * 12)
        for index in range(1024)
    )
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x12",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            str(video),
        ],
        input=pixels,
        capture_output=True,
        check=True,
    )
    reference = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    path = root / "v0.0.1/annotations/coco/instances_test.json"
    data = json.loads(path.read_text())
    indices = (
        list(range(0, 1024, 2))
        if selection == "sparse"
        else list(range(129)) + list(range(257, 322)) + [511, 700, 1023]
    )
    data["images"] = [
        {
            "id": index + 10,
            "video_id": "video_001",
            "frame_index": frame,
            "frame_tags": ["reviewed"],
        }
        for index, frame in enumerate(indices)
    ]
    path.write_text(json.dumps(data))
    output = VideoDataset(root, ffmpeg=ffmpeg).export_coco_dataset(
        tmp_path / "many_frames"
    )
    coco = json.loads((output / "annotations/instances_test.json").read_text())
    assert len(coco["images"]) == len(list(output.rglob("*.png"))) == len(indices)
    for record, frame in zip(coco["images"], indices, strict=True):
        with Image.open(output / "images/test" / record["file_name"]) as image:
            assert (
                image.convert("RGB").tobytes()
                == reference[frame * 576 : (frame + 1) * 576]
            )


@pytest.mark.parametrize(
    "failure",
    [
        "missing_frame",
        "wrong_dimensions",
        "unknown_video",
        "duplicate_frame",
        "outside_path",
    ],
)
def test_invalid_video_data_never_publishes_a_partial_image_dataset(
    video_archive: tuple[Path, str, bytes], tmp_path: Path, failure: str
) -> None:
    """
    Refuse bad metadata and incomplete decoding while cleaning staged image files.
    """
    root, ffmpeg, _ = video_archive
    path = root / "v0.0.1/annotations/coco/instances_test.json"
    data = json.loads(path.read_text())
    if failure == "missing_frame":
        data["images"][-1]["frame_index"] = 999
    elif failure == "wrong_dimensions":
        data["videos"][0]["width"] = 17
    elif failure == "unknown_video":
        data["images"][0]["video_id"] = "absent"
    elif failure == "duplicate_frame":
        data["images"][1]["frame_index"] = 0
    else:
        data["videos"][0]["filepath"] = "../outside.mp4"
    path.write_text(json.dumps(data))
    destination = tmp_path / "failed_export"
    with pytest.raises((ValueError, FileNotFoundError)):
        VideoDataset(root, ffmpeg=ffmpeg).export_coco_dataset(destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".failed_export_*"))
