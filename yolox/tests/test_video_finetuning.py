"""
Test strict pretrained export and basketball-video training provenance on CPU.
"""

import numpy as np
import pytest
import torch
import yaml
from dataset_builder import Dataset
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json
from detection_evaluation.onnx_finetuning_comparison import (
    create_session,
    describe_dataset,
)
from PIL import Image
from yolox.data.datasets.coco_classes import COCO_CLASSES

from yolox_pipeline import producer, yolox
from yolox_pipeline import video_finetuning as workflow


@pytest.fixture
def prepared_inputs(tmp_path, monkeypatch):
    """
    Supply a tiny image export and a local random 80-class checkpoint, offline.
    """
    root = tmp_path / "dataset/coco"
    frames = []
    for split in ("train", "val", "test"):
        images = []
        for image_id in (1, 2):
            name = f"video_{split}/frame_{image_id:06d}.png"
            path = root / "images" / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (20, 30, 40)).save(path)
            images.append(
                {"id": image_id, "file_name": name, "width": 32, "height": 32}
            )
            frames.append(
                {
                    "split": split,
                    "image_id": image_id,
                    "video_id": f"video_{split}",
                    "frame_index": image_id,
                }
            )
        (root / "annotations").mkdir(exist_ok=True)
        write_json(
            root / "annotations" / f"instances_{split}.json",
            {
                "info": {},
                "images": images,
                "categories": [{"id": 7, "name": "basketball"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 7,
                        "bbox": [4, 4, 8, 8],
                        "area": 64,
                        "iscrowd": 0,
                    }
                ],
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
    torch.set_num_threads(2)
    torch.manual_seed(42)
    experiment = yolox.YOLOXNanoExp(
        root, tmp_path, 2, 640, "pretrained", class_names=tuple(COCO_CLASSES)
    )
    checkpoint = tmp_path / "pretrained.pth"
    torch.save({"model": experiment.get_model().state_dict()}, checkpoint)
    monkeypatch.setattr(workflow, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(workflow, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(producer, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(producer, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(yolox, "ensure_pretrained_checkpoint", lambda *args: checkpoint)
    return root, describe_dataset(root, "0.0.23"), checkpoint


def test_real_80_class_export_preserves_weights_and_matches_raw_outputs(
    prepared_inputs,
):
    """
    Convert a real Nano graph, retain all classes, and compare numeric raw outputs.
    """
    root, dataset, checkpoint = prepared_inputs
    before = file_digest(checkpoint)
    manifest_path = workflow.export_pretrained(root, dataset)
    manifest = read_json(manifest_path)
    assert manifest["status"] == "completed"
    assert manifest["parity"]["passed"]
    assert manifest["onnx"]["output_shape"] == [1, 8400, 85]
    assert manifest["class_names"][32] == "sports ball"
    assert file_digest(checkpoint) == before
    session, contract = create_session(
        manifest_path.parent / manifest["onnx"]["path"], 80, "cpu"
    )
    experiment = yolox.YOLOXNanoExp(
        root, checkpoint.parent, 2, 640, "reference", class_names=tuple(COCO_CLASSES)
    )
    reference = yolox.load_trained_model(experiment, checkpoint, torch.device("cpu"))
    reference.head.decode_in_inference = False
    tensor = torch.rand(1, 3, 640, 640) * 255
    with torch.inference_mode():
        expected = reference(tensor).numpy()
    actual = session.run(None, {contract.input_name: tensor.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    assert workflow.export_pretrained(root, dataset) == manifest_path


def test_baseline_rejects_a_one_class_checkpoint(prepared_inputs, monkeypatch):
    """
    Never substitute randomly initialized predictors for the pretrained baseline.
    """
    root, dataset, checkpoint = prepared_inputs
    experiment = yolox.YOLOXNanoExp(root, root.parent, 2, 640, "wrong-head")
    torch.save({"model": experiment.get_model().state_dict()}, checkpoint)
    before = file_digest(checkpoint)
    with pytest.raises(RuntimeError, match="size mismatch"):
        workflow.export_pretrained(root, dataset)
    manifest = next((root.parents[1] / "models").rglob("model_manifest.json"))
    assert read_json(manifest)["status"] == "failed"
    assert file_digest(checkpoint) == before


def test_explicit_training_controls_and_resume_provenance(prepared_inputs, tmp_path):
    """
    Honor readable notebook settings and reject changed source bytes on resume.
    """
    root, dataset, checkpoint = prepared_inputs
    training = yolox.TrainingSettings(
        epochs=2,
        batch_size=2,
        train_batch_limit=None,
        image_size=640,
        seed=17,
        smoke_run=False,
        show_progress=False,
        verbose_output=False,
    )
    prepared = producer.prepare_experiment(
        Dataset(root.parent),
        model_name="nano",
        class_names=("basketball",),
        logical_dataset="basketball_videos",
        source_notebook="nb03.06.01.ipynb",
        env_prefix="YOLOX_VIDEO_NANO",
        device="cpu",
        settings=producer.ProducerSettings(training, benchmark=False),
    )
    assert prepared.settings.training is training
    assert prepared.device.type == "cpu"
    assert prepared.model.logical_dataset == "basketball_videos"
    record = workflow.record_training_inputs(prepared, dataset)
    assert record["pretrained_sha256"] == file_digest(checkpoint)
    assert len(record["skipped_classification_tensors"]) == 6
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="pretrained checkpoint differs"):
        workflow.record_training_inputs(prepared, dataset)


def test_real_fine_tuned_export_uses_one_class_and_records_selected_epoch(
    prepared_inputs,
    tmp_path,
    monkeypatch,
):
    """
    Exercise conversion from a selected one-class checkpoint without any fitting.
    """
    root, dataset, pretrained = prepared_inputs
    run = tmp_path / "selected_run"
    (run / "weights").mkdir(parents=True)
    experiment = yolox.YOLOXNanoExp(root, tmp_path, 2, 640, run.name)
    torch.save(
        {"model": experiment.get_model().state_dict(), "completed_epoch": 2},
        run / "weights/best_ckpt.pth",
    )
    write_json(
        run / "basketball_videos.json",
        {
            "dataset": dataset,
            "pretrained_sha256": file_digest(pretrained),
        },
    )
    (run / "args.yaml").write_text(
        yaml.safe_dump(
            {
                "classes": ["basketball"],
                "image_size": [640, 640],
                "nms_threshold": 0.65,
            }
        )
    )
    protocol = {
        "model": "yolox_nano",
        "logical_dataset": "basketball_videos",
        "smoke_run": False,
        "training_settings": {"seed": 42, "train_batch_limit": None},
    }
    monkeypatch.setattr(workflow, "read_run_protocol", lambda selected: protocol)
    monkeypatch.setattr(
        workflow,
        "read_training_record",
        lambda selected: {"attempts": [{"status": "completed"}]},
    )
    path = workflow.export_fine_tuned(run, root, dataset)
    manifest = read_json(path)
    assert manifest["onnx"]["output_shape"] == [1, 8400, 6]
    assert manifest["selected_epoch"] == 2
    assert manifest["pretrained_sha256"] == file_digest(pretrained)
    protocol["smoke_run"] = True
    with pytest.raises(ValueError, match="completed full"):
        workflow.export_fine_tuned(run, root, dataset)


def test_training_metadata_accepts_external_data_root(tmp_path):
    """
    Preserve an absolute dataset override outside the checkout on Renku.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    dataset = tmp_path / "mounted_data/coco"
    settings = yolox.TrainingSettings(2, 2, None, 640, 42, False, False, False)
    experiment = yolox.YOLOXNanoExp(dataset, workspace, 2, 640, "external-data")
    path = tmp_path / "args.yaml"
    yolox.write_run_metadata(
        path,
        experiment,
        dataset,
        workspace / "models/pretrained.pth",
        ("basketball",),
        torch.device("cpu"),
        settings,
        workspace,
    )
    assert yaml.safe_load(path.read_text())["dataset"] == str(dataset)
