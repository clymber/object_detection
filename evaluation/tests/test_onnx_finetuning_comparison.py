"""
Exercise the basketball comparison with real, small constant ONNX graphs.
"""

from contextlib import closing
from pathlib import Path
from threading import Event, Lock, current_thread
from types import SimpleNamespace

import numpy as np
import onnx
import pandas as pd
import pytest
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json
from PIL import Image

from detection_evaluation import onnx_finetuning_comparison as workflow
from detection_evaluation.onnx_inference import preprocess_yolox


@pytest.fixture
def coco_export(tmp_path):
    """
    Create disjoint video splits with two positive test frames and one negative.
    """
    root = tmp_path / "coco"
    frames = []
    for split in ("train", "val", "test"):
        video = f"video_{split}"
        images, annotations = [], []
        for image_id in (1, 2, 3):
            name = f"{video}/frame_{image_id:06d}.png"
            path = root / "images" / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(path)
            images.append(
                {"id": image_id, "file_name": name, "width": 32, "height": 32}
            )
            frames.append(
                {
                    "split": split,
                    "image_id": image_id,
                    "video_id": video,
                    "frame_index": image_id,
                }
            )
            if image_id < 3:
                annotations.append(
                    {
                        "id": image_id,
                        "image_id": image_id,
                        "category_id": 7,
                        "bbox": [4, 4, 8, 8],
                        "area": 64,
                        "iscrowd": 0,
                    }
                )
        (root / "annotations").mkdir(exist_ok=True)
        write_json(
            root / "annotations" / f"instances_{split}.json",
            {
                "info": {},
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 7, "name": "basketball"}],
            },
        )
    (root / "metadata").mkdir()
    write_json(
        root / "metadata/video_frames.json",
        {
            "source_dataset": "basketball_videos",
            "source_version": "v0.0.23",
            "source_annotation_sha256": {
                split: "a" * 64 for split in ("train", "val", "test")
            },
            "frames": frames,
        },
    )
    return root


def constant_export(root: Path, state: str, dataset: dict, probability: float):
    """
    Export a genuine raw-grid graph predicting the same source box in every image.
    """
    classes, target = workflow.MODEL_CLASSES[state]
    # 32px images are letterboxed to 640px: source xywh [4,4,8,8]
    # becomes center [160,160], size [160,160] in model coordinates.
    raw = np.zeros((1, 8400, 5 + classes), dtype=np.float32)
    raw[0, 0, :5] = [20, 20, np.log(20), np.log(20), 0.8]
    raw[0, 0, 5 + target] = probability
    if classes == 80:
        raw[0, :, 5] = 1.0  # A stronger other class must not replace sports ball.
    tensor = onnx.numpy_helper.from_array(raw)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Constant", [], ["output"], value=tensor)],
        "constant_detector",
        [
            onnx.helper.make_tensor_value_info(
                "images", onnx.TensorProto.FLOAT, [1, 3, 640, 640]
            )
        ],
        [
            onnx.helper.make_tensor_value_info(
                "output", onnx.TensorProto.FLOAT, list(raw.shape)
            )
        ],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 11)]
    )
    model.ir_version = 9
    directory = root / state
    directory.mkdir(parents=True)
    path = directory / "model.onnx"
    onnx.save(model, path)
    manifest = directory / "model_manifest.json"
    write_json(
        manifest,
        {
            "schema_version": 1,
            "workflow": "yolox_nano_basketball_videos",
            "status": "completed",
            "model_state": state,
            "num_classes": classes,
            "target_index": target,
            "settings": workflow.SETTINGS,
            "dataset": dataset,
            "parity": {"passed": True},
            "pretrained_sha256": "a" * 64,
            "checkpoint": {
                "path": str(directory / "source.pth"),
                "sha256": ("a" if state == "pretrained" else "b") * 64,
            },
            "onnx": {"path": path.name, "sha256": file_digest(path)},
        },
    )
    return manifest


def test_real_onnx_comparison_preserves_negatives_and_low_score_ap(
    coco_export, tmp_path, monkeypatch
):
    """
    Keep low-score AP predictions, pool F1 counts, and count a negative-frame FP.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    baseline = constant_export(tmp_path / "exports", "pretrained", dataset, 0.125)
    tuned = constant_export(tmp_path / "exports", "fine_tuned", dataset, 0.75)
    output = tmp_path / "results"
    pretrained = workflow.evaluate_export(baseline, coco_export, dataset, output)
    fine_tuned = workflow.evaluate_export(tuned, coco_export, dataset, output)
    assert pretrained["metrics"]["f1"] == 0
    assert pretrained["metrics"]["ap50"] > 0
    assert fine_tuned["metrics"]["precision"] == pytest.approx(2 / 3)
    assert fine_tuned["metrics"]["recall"] == 1
    assert fine_tuned["metrics"]["f1"] == pytest.approx(0.8)
    artifact = read_json(output / "fine_tuned/predictions.json")
    assert artifact["image_ids"] == [1, 2, 3]
    assert {row["category_id"] for row in artifact["predictions"]} == {7}
    table, report = workflow.write_comparison(pretrained, fine_tuned, output)
    assert list(table.columns) == ["model", *workflow.METRIC_KEYS]
    assert table.iloc[2]["f1"] == pytest.approx(0.8)
    assert "+80.00 percentage points" in report
    assert "ar100" not in (output / "comparison.json").read_text()
    def unexpected_preparation(*args):
        """
        Reject unnecessary image loading when predictions can be reused.
        """
        pytest.fail("Cached predictions must not prepare images again")

    monkeypatch.setattr(workflow, "_prepare_image", unexpected_preparation)
    reused = workflow.evaluate_export(
        baseline, coco_export, dataset, output, num_workers=0, prefetch=1
    )
    assert reused == pretrained


@pytest.mark.parametrize("max_images", [None, 2])
def test_example_counts_cover_evaluated_images_and_match_metrics(
    coco_export, tmp_path, monkeypatch, max_images
):
    """
    Count misses and negative-frame false positives from saved full or smoke results.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    baseline = constant_export(tmp_path / "exports", "pretrained", dataset, 0.125)
    tuned = constant_export(tmp_path / "exports", "fine_tuned", dataset, 0.75)
    results = [
        workflow.evaluate_export(
            manifest, coco_export, dataset, tmp_path / "results", max_images=max_images
        )
        for manifest in (baseline, tuned)
    ]

    def unexpected_inference(*args):
        """
        Reject inference when examples and counts should use saved predictions.
        """
        pytest.fail("Box-count tables must reuse saved predictions")

    monkeypatch.setattr(workflow, "create_session", unexpected_inference)
    output = tmp_path / "examples"
    selected = [3, 1] if max_images is None else [2, 1]
    paths = workflow.write_prediction_examples(
        *results, coco_export, output, image_ids=selected
    )
    assert [path.stem for path in paths] == [f"image_{value}" for value in selected]
    summary = pd.read_csv(output / "bbox_summary.csv").set_index("model")
    example_counts = pd.read_csv(output / "bbox_counts.csv")
    assert example_counts["image_id"].drop_duplicates().tolist() == selected
    image_count = 3 if max_images is None else 2
    assert summary.loc["COCO-pretrained"].to_dict() == {
        "images": image_count,
        "ground_truth": 2,
        "predicted": 0,
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 2,
    }
    assert summary.loc["Fine-tuned"].to_dict() == {
        "images": image_count,
        "ground_truth": 2,
        "predicted": image_count,
        "true_positives": 2,
        "false_positives": image_count - 2,
        "false_negatives": 0,
    }
    for label, result in zip(("COCO-pretrained", "Fine-tuned"), results, strict=True):
        counts = summary.loc[label]
        tp, fp, fn = (
            counts["true_positives"],
            counts["false_positives"],
            counts["false_negatives"],
        )
        assert counts["ground_truth"] == tp + fn
        assert counts["predicted"] == tp + fp
        assert result["metrics"]["f1"] == pytest.approx(
            2 * tp / (counts["ground_truth"] + counts["predicted"])
        )
    if max_images is None:
        negative = example_counts.query("image_id == 3 and model == 'Fine-tuned'")
        assert negative.iloc[0]["ground_truth"] == 0
        assert negative.iloc[0]["false_positives"] == 1


def test_parallel_preparation_is_bounded_and_preserves_order(monkeypatch):
    """
    Allow out-of-order worker completion without reading the whole dataset ahead.
    """
    requested, completed = [], []
    second_finished, lock = Event(), Lock()

    def images():
        """
        Record how far preparation reads ahead of the consumer.
        """
        for image_id in range(12):
            requested.append(image_id)
            yield {"id": image_id}

    def prepare(dataset_dir, image):
        """
        Finish the second image before the first to exercise ordered delivery.
        """
        image_id = image["id"]
        if image_id == 0:
            assert second_finished.wait(timeout=5)
        with lock:
            completed.append(image_id)
        if image_id == 1:
            second_finished.set()
        return image_id

    monkeypatch.setattr(workflow, "_prepare_image", prepare)
    with closing(
        workflow._prepared_images(Path("unused"), images(), num_workers=2, prefetch=3)
    ) as prepared:
        first = next(prepared)
        assert first == ({"id": 0}, 0)
        assert len(requested) <= 4  # Current image plus three ahead.
        assert completed.index(1) < completed.index(0)
        remaining = list(prepared)
    assert [image["id"] for image, _ in [first, *remaining]] == list(range(12))
    assert [value for _, value in [first, *remaining]] == list(range(12))


def test_parallel_preparation_preserves_image_tensors(coco_export):
    """
    Produce exactly the same geometry and tensors with serial or parallel loading.
    """
    images = read_json(coco_export / "annotations/instances_test.json")["images"]
    for image in images:
        Image.new("RGB", (32, 32), (image["id"] * 50, 20, 30)).save(
            workflow.image_path(coco_export, "test", image)
        )
    serial = list(
        workflow._prepared_images(coco_export, images, num_workers=0, prefetch=1)
    )
    parallel = list(
        workflow._prepared_images(coco_export, images, num_workers=4, prefetch=2)
    )
    pairs = zip(serial, parallel, strict=True)
    for (first_image, first), (second_image, second) in pairs:
        assert first_image == second_image
        assert first.original_width == second.original_width
        assert first.original_height == second.original_height
        assert first.scale == second.scale
        assert first.pad_left == second.pad_left
        assert first.pad_top == second.pad_top
        np.testing.assert_array_equal(first.tensor, second.tensor)


@pytest.mark.parametrize("state", ["pretrained", "fine_tuned"])
def test_parallel_loading_preserves_predictions_and_metrics(
    coco_export, tmp_path, state
):
    """
    Preserve complete prediction artifacts and metrics across loading schedules.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    manifest = constant_export(tmp_path / "exports", state, dataset, 0.75)
    serial = workflow.evaluate_export(
        manifest, coco_export, dataset, tmp_path / "serial", num_workers=0
    )
    parallel = workflow.evaluate_export(
        manifest, coco_export, dataset, tmp_path / "parallel", num_workers=4, prefetch=2
    )
    assert serial["metrics"] == parallel["metrics"]
    serial_artifact = read_json(Path(serial["predictions"]))
    parallel_artifact = read_json(Path(parallel["predictions"]))
    assert serial_artifact == parallel_artifact


@pytest.mark.parametrize(
    ("num_workers", "prefetch", "message"),
    [
        (-1, 4, "num_workers"),
        (True, 4, "num_workers"),
        (1, 0, "prefetch"),
        (1, False, "prefetch"),
    ],
)
def test_loading_options_are_validated_before_io(num_workers, prefetch, message):
    """
    Reject invalid loading limits before opening manifests or creating outputs.
    """
    with pytest.raises(ValueError, match=message):
        workflow.evaluate_export(
            Path("unused.json"),
            Path("unused"),
            {},
            Path("unused"),
            num_workers=num_workers,
            prefetch=prefetch,
        )


def test_target_selection_precedes_nms_and_detection_limit(monkeypatch):
    """
    A stronger COCO class cannot suppress or consume the target detection slot.
    """
    transform = preprocess_yolox(Image.new("RGB", (32, 32)), 32, 32)
    raw = np.zeros((1, 21, 85), dtype=np.float32)
    raw[0, :, 4] = 0.9
    raw[0, :, 5] = 1.0
    raw[0, 3, 37] = 0.6
    monkeypatch.setitem(workflow.SETTINGS, "max_detections", 1)
    rows = workflow.decode_target(raw, transform, 7, 32)
    assert len(rows) == 1
    assert rows[0].category_id == 7
    assert rows[0].score == pytest.approx(0.54)


def test_smoke_and_changed_graphs_cannot_enter_comparison(coco_export, tmp_path):
    """
    Mark partial inference honestly and reject modified export bytes.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    baseline = constant_export(tmp_path / "exports", "pretrained", dataset, 0.75)
    result = workflow.evaluate_export(
        baseline, coco_export, dataset, tmp_path / "smoke", max_images=1
    )
    artifact = read_json(tmp_path / "smoke/pretrained/predictions.json")
    assert artifact["image_ids"] == [1]
    assert artifact["metadata"]["smoke_run"] is True
    with pytest.raises(ValueError, match="Smoke"):
        workflow.write_comparison(
            result, {**result, "model_state": "fine_tuned"}, tmp_path / "comparison"
        )
    graph = baseline.parent / "model.onnx"
    graph.write_bytes(graph.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="ONNX checksum"):
        workflow.load_export_manifest(baseline, dataset)


@pytest.mark.parametrize("num_workers", [0, 4])
@pytest.mark.parametrize("failure", ["read", "dimensions"])
def test_failed_image_preparation_does_not_publish_predictions(
    coco_export, tmp_path, num_workers, failure
):
    """
    An inference error is not published as an empty negative-frame detection.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    baseline = constant_export(tmp_path / "exports", "pretrained", dataset, 0.75)
    image = coco_export / "images/test/video_test/frame_000002.png"
    if failure == "read":
        image.write_bytes(b"broken")
    else:
        Image.new("RGB", (16, 16)).save(image)
    with pytest.raises(OSError if failure == "read" else ValueError):
        workflow.evaluate_export(
            baseline,
            coco_export,
            dataset,
            tmp_path / "results",
            num_workers=num_workers,
        )
    assert not (tmp_path / "results/pretrained/predictions.json").exists()
    assert not (tmp_path / "results/pretrained/metrics.json").exists()


def test_inference_failure_stops_loading_workers(coco_export, tmp_path, monkeypatch):
    """
    Close the preparation iterator and join workers when inference processing fails.
    """
    dataset = workflow.describe_dataset(coco_export, "0.0.23")
    baseline = constant_export(tmp_path / "exports", "pretrained", dataset, 0.75)
    workers, lock = set(), Lock()
    original_prepare = workflow._prepare_image

    def prepare(dataset_dir, image):
        """
        Retain worker thread handles to check cleanup after the consumer fails.
        """
        with lock:
            workers.add(current_thread())
        return original_prepare(dataset_dir, image)

    def fail_decoding(*args):
        """
        Fail on the consumer thread while preparation has work queued.
        """
        raise RuntimeError("Postprocessing failed")

    monkeypatch.setattr(workflow, "_prepare_image", prepare)
    monkeypatch.setattr(workflow, "decode_target", fail_decoding)
    with pytest.raises(RuntimeError, match="Postprocessing failed"):
        workflow.evaluate_export(baseline, coco_export, dataset, tmp_path / "results")
    assert workers
    assert all(not worker.is_alive() for worker in workers)
    assert not (tmp_path / "results/pretrained/predictions.json").exists()
    assert not (tmp_path / "results/pretrained/metrics.json").exists()


def test_dataset_version_frames_and_video_overlap_are_checked(coco_export):
    """
    Reject moving versions and frame leakage even when image IDs differ.
    """
    with pytest.raises(ValueError, match="version"):
        workflow.describe_dataset(coco_export, "0.0.22")
    path = coco_export / "metadata/video_frames.json"
    sidecar = read_json(path)
    sidecar["frames"][-1]["video_id"] = "video_train"
    write_json(path, sidecar)
    with pytest.raises(ValueError, match="provenance"):
        workflow.describe_dataset(coco_export, "0.0.23")


@pytest.mark.parametrize("device", ["mps", "coreml"])
def test_apple_devices_use_coreml_with_cpu_operator_fallback(monkeypatch, device):
    """
    Accept Apple device names and retain the graph contract and CPU fallback.
    """
    import onnxruntime as ort

    calls = {}
    session = SimpleNamespace(
        disable_fallback=lambda: calls.update(fallback_disabled=True),
        get_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        get_inputs=lambda: [
            SimpleNamespace(
                name="images", shape=[1, 3, 640, 640], type="tensor(float)"
            )
        ],
        get_outputs=lambda: [
            SimpleNamespace(
                name="output", shape=[1, 8400, 85], type="tensor(float)"
            )
        ],
    )

    def open_session(path, options, *, providers):
        """
        Capture provider selection without requiring Apple hardware in tests.
        """
        calls.update(path=path, providers=providers)
        return session

    monkeypatch.setattr(ort, "get_available_providers", session.get_providers)
    monkeypatch.setattr(ort, "InferenceSession", open_session)
    actual, contract = workflow.create_session(Path("model.onnx"), 80, device)
    assert actual is session
    assert contract.input_name == "images"
    assert calls["fallback_disabled"] is True
    assert calls["providers"] == [
        (
            "CoreMLExecutionProvider",
            {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "CPUAndGPU",
                "RequireStaticInputShapes": "1",
            },
        ),
        "CPUExecutionProvider",
    ]


@pytest.mark.parametrize(
    ("device", "provider"),
    [
        ("cuda", "CUDAExecutionProvider"),
        ("mps", "CoreMLExecutionProvider"),
        ("coreml", "CoreMLExecutionProvider"),
    ],
)
def test_requested_accelerator_must_be_available(monkeypatch, device, provider):
    """
    Reject missing accelerators before ONNX Runtime can substitute CPU.
    """
    import onnxruntime as ort

    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(RuntimeError, match=f"{provider} is unavailable"):
        workflow.create_session(Path("unused.onnx"), 80, device)


@pytest.mark.parametrize(
    ("device", "provider"),
    [
        ("cuda", "CUDAExecutionProvider"),
        ("mps", "CoreMLExecutionProvider"),
        ("coreml", "CoreMLExecutionProvider"),
    ],
)
def test_requested_accelerator_cannot_silently_initialize_cpu(
    monkeypatch, device, provider
):
    """
    Fail before inference if ONNX Runtime drops the requested accelerator.
    """
    import onnxruntime as ort

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: [provider, "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "preload_dlls", lambda **kwargs: None)
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *args, **kwargs: SimpleNamespace(
            disable_fallback=lambda: None,
            get_providers=lambda: ["CPUExecutionProvider"],
        ),
    )
    with pytest.raises(RuntimeError, match=f"Requested {provider}"):
        workflow.create_session(Path("unused.onnx"), 80, device)
