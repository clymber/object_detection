"""
Record basketball-video training inputs and export the two Nano checkpoints.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
import yaml
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json
from detection_evaluation import read_run_protocol, read_training_record
from detection_evaluation.onnx_finetuning_comparison import (
    MODEL_CLASSES,
    SETTINGS,
    create_session,
    decode_target,
    image_path,
    load_export_manifest,
)
from detection_evaluation.onnx_inference import preprocess_yolox
from detection_evaluation.runtime_workflow import (
    compare_detections,
    development_selection,
    workspace_path,
)
from PIL import Image
from yolox.data.datasets.coco_classes import COCO_CLASSES

from . import yolox
from .config import OUTPUT_ROOT, WORKSPACE_ROOT


def record_training_inputs(prepared, dataset: dict) -> dict:
    """
    Pin the full dataset release and exact pretrained bytes, including on resume.
    """
    if prepared.settings.training.image_size != SETTINGS["resolution"]:
        raise ValueError("The basketball-video comparison uses image_size=640")
    record = {
        "dataset": dataset,
        "pretrained_url": yolox.YOLOX_NANO_WEIGHTS_URL,
        "pretrained_sha256": file_digest(prepared.pretrained_path),
        "checkpoint_selection": "maximum validation AP50-95",
        "initialization": "COCO features; reinitialize incompatible class predictors",
        "skipped_classification_tensors": [
            f"head.cls_preds.{index}.{parameter}"
            for index in range(3)
            for parameter in ("weight", "bias")
        ],
    }
    destination = prepared.run_dir / "basketball_videos.json"
    if destination.is_file():
        if read_json(destination) != record:
            raise ValueError("Resume dataset or pretrained checkpoint differs")
    else:
        if prepared.settings.training.run_mode is yolox.RunMode.RESUME:
            raise FileNotFoundError(f"Missing training input record: {destination}")
        write_json(destination, record)
    return record


def export_pretrained(
    dataset_dir: Path,
    dataset: dict,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Export the unchanged official 80-class model without a training run.
    """
    checkpoint = yolox.ensure_pretrained_checkpoint(
        WORKSPACE_ROOT / "models/pretrained/yolox/yolox_nano.pth",
        yolox.YOLOX_NANO_WEIGHTS_URL,
    )
    return _export(
        checkpoint,
        dataset_dir,
        dataset,
        state="pretrained",
        name="pretrained",
        class_names=tuple(COCO_CLASSES),
        pretrained_sha256=file_digest(checkpoint),
        overwrite=overwrite,
    )


def export_fine_tuned(
    run_dir: Path,
    dataset_dir: Path,
    dataset: dict,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Export one explicitly selected completed full basketball-video run.
    """
    run_dir = workspace_path(run_dir)
    protocol = read_run_protocol(run_dir)
    attempts = read_training_record(run_dir)["attempts"]
    if (
        protocol["model"] != "yolox_nano"
        or protocol["logical_dataset"] != "basketball_videos"
        or protocol["smoke_run"]
        or protocol["training_settings"]["train_batch_limit"] is not None
        or not attempts
        or attempts[-1]["status"] != "completed"
        or any(row["status"] == "running" for row in attempts)
    ):
        raise ValueError("Select a completed full basketball_videos YOLOX Nano run")
    inputs = read_json(run_dir / "basketball_videos.json")
    if inputs["dataset"] != dataset:
        raise ValueError("Export dataset differs from the recorded training inputs")
    args = yaml.safe_load((run_dir / "args.yaml").read_text())
    if (
        args["classes"] != ["basketball"]
        or args["image_size"] != [640, 640]
        or args["nms_threshold"] != SETTINGS["nms_iou"]
    ):
        raise ValueError("Training class/resolution/NMS differs from the comparison")
    return _export(
        run_dir / "weights/best_ckpt.pth",
        dataset_dir,
        dataset,
        state="fine_tuned",
        name=run_dir.name,
        class_names=("basketball",),
        pretrained_sha256=inputs["pretrained_sha256"],
        overwrite=overwrite,
        training_run=run_dir,
        seed=protocol["training_settings"]["seed"],
    )


def _export(
    checkpoint: Path,
    dataset_dir: Path,
    dataset: dict,
    *,
    state: str,
    name: str,
    class_names: tuple[str, ...],
    pretrained_sha256: str,
    overwrite: bool,
    training_run: Path | None = None,
    seed: int = 42,
) -> Path:
    """
    Convert fresh checkpoint state and accept it only after validation-image parity.
    """
    dataset_dir = workspace_path(dataset_dir)
    checkpoint = checkpoint.resolve()
    checkpoint_sha256 = file_digest(checkpoint)
    relative = Path("basketball_videos/yolox_nano") / name
    export_dir = WORKSPACE_ROOT / "models/exports" / relative
    report_dir = OUTPUT_ROOT / "exports" / relative
    manifest_path = export_dir / "model_manifest.json"
    if manifest_path.is_file() and not overwrite:
        saved = load_export_manifest(manifest_path, dataset)
        if (
            saved["checkpoint"]["sha256"] != checkpoint_sha256
            or saved["pretrained_sha256"] != pretrained_sha256
        ):
            raise ValueError(
                "Checkpoint changed; set REEXPORT=True to replace the export"
            )
        return manifest_path
    export_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    num_classes, target_index = MODEL_CLASSES[state]
    manifest = {
        "schema_version": 1,
        "workflow": "yolox_nano_basketball_videos",
        "status": "running",
        "model_state": state,
        "num_classes": num_classes,
        "target_index": target_index,
        "class_names": class_names,
        "dataset": dataset,
        "settings": SETTINGS,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256},
        "pretrained_url": yolox.YOLOX_NANO_WEIGHTS_URL,
        "pretrained_sha256": pretrained_sha256,
        "training_run": str(training_run) if training_run else None,
        "opset": 11,
        "versions": {
            "torch": str(torch.__version__),
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    write_json(manifest_path, manifest)
    try:
        torch.set_num_threads(4)
        experiment = yolox.YOLOXNanoExp(
            dataset_dir=dataset_dir,
            output_dir=report_dir,
            max_epoch=1,
            image_size=640,
            project_name=name,
            class_names=class_names,
            seed=seed,
        )
        experiment.nmsthre = SETTINGS["nms_iou"]
        # The existing exporter loads the complete state dict strictly, including
        # the 80-class predictors for the baseline; it never calls fine-tuning.
        graph = export_dir / "onnx/model.onnx"
        with tempfile.TemporaryDirectory(dir=export_dir) as temporary:
            staged = yolox.export_trained_model_to_onnx(
                experiment, checkpoint, Path(temporary) / "model.onnx"
            )
            graph.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(graph)
        session, contract = create_session(graph, num_classes, "cpu")
        manifest["onnx"] = {
            "path": graph.relative_to(export_dir).as_posix(),
            "sha256": file_digest(graph),
            "input_shape": session.get_inputs()[0].shape,
            "output_shape": session.get_outputs()[0].shape,
        }
        reference = yolox.load_trained_model(
            experiment, checkpoint, torch.device("cpu")
        )
        reference.head.decode_in_inference = False
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
        manifest["selected_weights"] = (
            "ema_model" if state_dict.get("ema_model") else "model"
        )
        if state == "fine_tuned":
            manifest["selected_epoch"] = state_dict["completed_epoch"]
            manifest["checkpoint_selection"] = "maximum validation AP50-95"
        del state_dict
        annotation_path = dataset_dir / "annotations/instances_val.json"
        if file_digest(annotation_path) != dataset["annotation_sha256"]["val"]:
            raise ValueError("Validation annotations changed after dataset inspection")
        coco = read_json(annotation_path)
        selection = development_selection(coco, file_digest(annotation_path))
        by_id = {image["id"]: image for image in coco["images"]}
        checks = []
        for image_id in selection["image_ids"]:
            image = by_id[image_id]
            with Image.open(image_path(dataset_dir, "val", image)) as opened:
                transform = preprocess_yolox(opened, 640, 640)
            with torch.inference_mode():
                expected = reference(torch.from_numpy(transform.tensor)).numpy()
            actual = session.run(None, {contract.input_name: transform.tensor})[0]
            expected_rows = [
                row.as_coco()
                for row in decode_target(
                    expected, transform, dataset["category_id"], target_index
                )
            ]
            actual_rows = [
                row.as_coco()
                for row in decode_target(
                    actual, transform, dataset["category_id"], target_index
                )
            ]
            checks.append(
                {
                    "image_id": image_id,
                    **compare_detections(
                        expected_rows, actual_rows, image["width"], image["height"]
                    ),
                }
            )
        parity = {
            "selection": selection,
            "images": checks,
            "passed": bool(checks) and all(row["passed"] for row in checks),
        }
        write_json(report_dir / "parity.json", parity)
        manifest["parity"] = {
            "passed": parity["passed"],
            "image_ids": selection["image_ids"],
            "annotation_sha256": selection["annotation_sha256"],
            "report": str(report_dir / "parity.json"),
        }
        if file_digest(checkpoint) != checkpoint_sha256:
            raise RuntimeError("Source checkpoint changed during export")
        if not parity["passed"]:
            raise RuntimeError(
                f"ONNX parity failed; inspect {report_dir / 'parity.json'}"
            )
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(manifest_path, manifest)
        raise
    write_json(manifest_path, manifest)
    return manifest_path
