"""
Exercise standalone CVAT annotations through the public video and export APIs.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import supervision as sv
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json

from rfdetr_pipeline.cvat_preannotation import (
    TASK_VIDEOS,
    CvatReader,
    export_cvat_xml,
    regenerate_annotations,
    run_preannotation,
    select_small_checkpoint,
    validate_cvat_xml,
    validate_inputs,
)


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, dict, dict]:
    """
    Supply four non-square three-frame videos and a snapshot with manual Task 8.
    """
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    for filename in TASK_VIDEOS.values():
        writer = cv2.VideoWriter(
            str(video_dir / filename), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 32)
        )
        assert writer.isOpened()
        for index in range(3):
            frame = np.full((32, 64, 3), (160, 30 + index, 10), dtype=np.uint8)
            writer.write(frame)
        writer.release()
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"fake checkpoint")
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_digest(checkpoint),
    }
    snapshot = {
        "schema_version": 1,
        "base_url": "http://localhost:8080",
        "project_id": 2,
        "observed_at": "2026-12-02T00:00:00+00:00",
        "tasks": [
            {
                "id": task_id,
                "project_id": 2,
                "source_name": filename,
                "name": f"Task & {task_id}",
                "subset": "Test",
                "label_name": "basketball",
                "label_id": 19,
                "size": 3,
                "start_frame": 0,
                "stop_frame": 2,
                "width": 64,
                "height": 32,
                "frame_filter": "step=1",
                "deleted_frames": [],
                "annotation_counts": {
                    "tags": 0,
                    "shapes": 0,
                    "tracks": 10 if task_id == 8 else 0,
                },
            }
            for task_id, filename in TASK_VIDEOS.items()
        ],
    }
    return video_dir, snapshot, metadata


class FakeModel:
    """
    Return several boxes, an empty frame, and a final box for every test video.
    """

    class_names = ("basketball",)
    model = SimpleNamespace(device="cpu")

    def __init__(self, failure: int | None = None) -> None:
        """
        Count calls and optionally fail at an explicit frame call.
        """
        self.calls = 0
        self.failure = failure

    def predict(self, image: np.ndarray, **kwargs: dict) -> sv.Detections:
        """
        Check RGB input and include a background prediction to exercise filtering.
        """
        self.calls += 1
        assert image[0, 0, 2] > image[0, 0, 0] + 100
        assert kwargs == {"threshold": 0.25, "include_source_image": False}
        if self.calls == self.failure:
            raise RuntimeError("injected prediction failure")
        position = (self.calls - 1) % 3
        if position == 1:
            return sv.Detections.empty()
        if position == 2:
            return sv.Detections(
                xyxy=np.array([[50, 20, 64, 32]], dtype=float),
                confidence=np.array([0.8]),
                class_id=np.array([0]),
            )
        return sv.Detections(
            xyxy=np.array(
                [
                    [-2, 3, 15, 20],
                    [30, 4, 45, 25],
                    [70, 4, 80, 20],
                    [20, 1, 22, 3],
                    [1, 1, 4, 4],
                ],
                dtype=float,
            ),
            confidence=np.array([0.9, 0.4, 0.8, 0.99, 0.1]),
            class_id=np.array([0, 0, 0, 1, 0]),
        )


def test_full_execution_generates_four_files_and_regenerates(
    tmp_path: Path,
    inputs: tuple[Path, dict, dict],
) -> None:
    """
    Preserve raw detections, standalone shapes, full coverage, and manual work.
    """
    video_dir, snapshot, metadata = inputs
    original = json.dumps(snapshot, sort_keys=True)
    model = FakeModel()
    output = run_preannotation(
        model, snapshot, video_dir, metadata, output_root=tmp_path, show_progress=False
    )
    manifest = read_json(output / "manifest.json")
    assert manifest["status"] == "completed"
    assert model.calls == 12
    assert json.dumps(snapshot, sort_keys=True) == original
    assert len(list((output / "annotations").glob("*.xml"))) == 4
    for task, result in zip(snapshot["tasks"], manifest["tasks"], strict=True):
        assert result["processed_frames"] == 3
        assert result["frames_without_predictions"] == 1
        assert result["import_decision"] == "pending"
        assert result["would_replace_existing"] is (task["id"] == 8)
        assert result["clipped_boxes"] == 1
        assert result["rejected_boxes"] == 1
        root = ET.parse(output / result["xml_path"]).getroot()
        assert root.findtext("meta/task/name") == task["name"]
        assert root.findall("track") == []
        frames = root.findall("image")
        assert [frame.get("id") for frame in frames] == ["0", "1", "2"]
        assert [len(frame) for frame in frames] == [2, 0, 1]
        assert frames[0][0].attrib["xtl"] == "0.0"
        assert frames[2][0].attrib["xbr"] == "64.0"
        records = [
            json.loads(line)
            for line in (output / result["detections_path"]).read_text().splitlines()
        ]
        assert records[0]["detections"][0]["bbox"][0] == -2
        assert records[1]["detections"] == []
        assert records[2]["timestamp_s"] == 0.2
        assert result["previews"]
    regenerated = regenerate_annotations(output, 0.85)
    assert model.calls == 12
    assert len(list(regenerated.glob("*.xml"))) == 4
    assert read_json(regenerated / "manifest.json")["tasks"][2][
        "would_replace_existing"
    ]
    for path in regenerated.glob("*.xml"):
        root = ET.parse(path).getroot()
        assert len(root.findall(".//box")) == 1
        assert len(root.findall("image")) == 3
    with pytest.raises(ValueError, match="lower threshold"):
        regenerate_annotations(output, 0.1)


@pytest.mark.parametrize("failure", ["prediction", "short", "long", "nonfinite"])
def test_failures_never_publish_a_complete_import_file(
    tmp_path: Path,
    inputs: tuple[Path, dict, dict],
    failure: str,
) -> None:
    """
    Keep failed coverage and prediction runs explicitly partial with no final XML.
    """
    video_dir, snapshot, metadata = inputs
    model = FakeModel(failure=2 if failure == "prediction" else None)
    if failure in ("short", "long"):
        snapshot["tasks"][0]["size"] = 4 if failure == "short" else 2
        snapshot["tasks"][0]["stop_frame"] = snapshot["tasks"][0]["size"] - 1
    if failure == "nonfinite":

        def predict(image: np.ndarray, **kwargs: dict) -> sv.Detections:
            """
            Return corrupt source geometry for the actual public video path.
            """
            return sv.Detections(
                xyxy=np.array([[np.nan, 1, 2, 3]]),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )

        model.predict = predict
    with pytest.raises(RuntimeError, match="Task 6 failed"):
        run_preannotation(
            model,
            snapshot,
            video_dir,
            metadata,
            output_root=tmp_path,
            show_progress=False,
        )
    output = next((tmp_path / "rfdetr/cvat_preannotation").iterdir())
    manifest = read_json(output / "manifest.json")
    assert manifest["status"] == "failed"
    assert manifest["tasks"][0]["generation_status"] == "failed"
    assert not list(output.rglob("*.xml"))
    with pytest.raises(ValueError, match="complete execution"):
        regenerate_annotations(output, 0.25)


def test_bounded_samples_and_previous_executions_are_separate(
    tmp_path: Path,
    inputs: tuple[Path, dict, dict],
) -> None:
    """
    Even generous frame limits remain samples and reruns never replace artifacts.
    """
    video_dir, snapshot, metadata = inputs
    outputs = [
        run_preannotation(
            FakeModel(),
            snapshot,
            video_dir,
            metadata,
            output_root=tmp_path,
            max_frames=99,
            show_progress=False,
        )
        for _ in range(2)
    ]
    assert outputs[0] != outputs[1]
    for output in outputs:
        manifest = read_json(output / "manifest.json")
        assert manifest["status"] == "sample_completed"
        assert not (output / "annotations").exists()
        assert len(list((output / "samples").glob("*.xml"))) == 4
        regenerated = regenerate_annotations(output, 0.25)
        assert read_json(regenerated / "manifest.json")["coverage"] == "sample"


@pytest.mark.parametrize("mutation", ["step", "deleted", "identity", "duplicates"])
def test_input_validation_rejects_ambiguous_mappings(
    inputs: tuple[Path, dict, dict],
    mutation: str,
) -> None:
    """
    Reject sampled, deleted, mismatched, or duplicate frame sources before inference.
    """
    video_dir, snapshot, _ = inputs
    if mutation == "step":
        snapshot["tasks"][0]["frame_filter"] = "step=2"
    elif mutation == "deleted":
        snapshot["tasks"][0]["deleted_frames"] = [1]
    elif mutation == "identity":
        snapshot["tasks"][0]["source_name"] = "wrong.mp4"
    else:
        snapshot["tasks"].append(snapshot["tasks"][0])
    with pytest.raises(ValueError):
        validate_inputs(snapshot, video_dir)


def test_export_rejects_frame_gaps_and_track_xml(
    tmp_path: Path,
    inputs: tuple[Path, dict, dict],
) -> None:
    """
    Do not publish skipped frames or accept object tracks as validated shapes.
    """
    _, snapshot, _ = inputs
    task = snapshot["tasks"][0]
    detections = tmp_path / "detections.jsonl"
    detections.write_text(json.dumps({"frame_index": 1, "detections": []}) + "\n")
    output = tmp_path / "output.xml"
    with pytest.raises(ValueError, match="consecutive"):
        export_cvat_xml(
            detections,
            task,
            output,
            frame_count=1,
            confidence_threshold=0.25,
            prediction_threshold=0.25,
        )
    assert not output.exists()
    tracked = tmp_path / "track.xml"
    tracked.write_text('<annotations><track id="0" /></annotations>')
    with pytest.raises(ValueError, match="tracks"):
        validate_cvat_xml(tracked, task, 0)


def test_reader_snapshots_are_read_only_and_exclude_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Fetch all four task sources and manual counts with GET requests only.
    """
    from io import BytesIO

    requests = []

    def urlopen(request: Any, timeout: int) -> BytesIO:
        """
        Supply API responses while asserting no annotation mutation is attempted.
        """
        requests.append(request)
        assert request.get_method() == "GET"
        url = request.full_url
        if "/projects/" in url:
            data = {"name": "youtube videos"}
        elif "/labels?" in url:
            data = {
                "results": [{"name": "basketball", "id": 4, "type": "rectangle"}],
                "next": None,
            }
        elif url.endswith("/annotations"):
            data = {"tags": [], "shapes": [], "tracks": [{"shapes": [{}]}]}
        elif url.endswith("/data/meta"):
            task_id = int(url.split("/tasks/")[1].split("/")[0])
            data = {
                "frames": [{"name": TASK_VIDEOS[task_id], "width": 64, "height": 32}],
                "size": 3,
                "start_frame": 0,
                "stop_frame": 2,
                "frame_filter": "step=1",
                "deleted_frames": [],
            }
        else:
            data = {"project_id": 2, "name": "task", "subset": "Test"}
        return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    snapshot = CvatReader("http://localhost:8080", "secret-token").snapshot(2)
    assert len(requests) == 14
    assert [task["id"] for task in snapshot["tasks"]] == [6, 7, 8, 9]
    assert snapshot["tasks"][2]["annotation_counts"]["tracks"] == 1
    assert "secret-token" not in json.dumps(snapshot)


def test_checkpoint_selection_filters_newer_incomplete_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Choose an eligible completed Small run and reject a pinned invalid checkpoint.
    """
    import detection_evaluation

    def protocol(run: Path) -> dict:
        """
        Keep model identity stable while training status distinguishes the runs.
        """
        return {
            "model": "rfdetr_small",
            "logical_dataset": "basketball",
            "smoke_run": False,
            "training_settings": {"resolution": 640},
        }

    def training(run: Path) -> dict:
        """
        Identify the newer incomplete training directory.
        """
        return {
            "summary": {
                "status": "completed" if run.name.endswith("old") else "running"
            }
        }

    monkeypatch.setattr(detection_evaluation, "read_run_protocol", protocol)
    monkeypatch.setattr(detection_evaluation, "read_training_record", training)
    for name in ["rfdetr_small_old", "rfdetr_small_new"]:
        run = tmp_path / name
        run.mkdir()
        (run / "checkpoint_best_total.pth").write_bytes(b"weights")
        write_json(
            run / "dataset_manifest.json",
            {
                "category_mapping": {
                    "class_names": ["basketball"],
                    "prediction_to_source": {"0": 19},
                }
            },
        )
    selected = select_small_checkpoint(tmp_path)
    assert selected["run_dir"].name == "rfdetr_small_old"
    assert selected["category_id"] == 19
    assert selected["rejected"]
    with pytest.raises(ValueError, match="explicit checkpoint"):
        select_small_checkpoint(
            tmp_path, tmp_path / "rfdetr_small_new/checkpoint_best_total.pth"
        )
    with pytest.raises(ValueError, match="explicit checkpoint"):
        select_small_checkpoint(tmp_path, tmp_path / "rfdetr_small_old/other.pth")
