"""
Evaluate the pretrained and fine-tuned basketball-video ONNX models.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from detection_common.utils.digest import file_digest, json_digest
from detection_common.utils.json_io import read_json, write_json
from PIL import Image

from .metrics import (
    evaluate_predictions,
    match_prediction_counts,
    read_prediction_artifact,
    write_prediction_artifact,
)
from .onnx_inference import (
    ImageTransform,
    ModelFamilies,
    decode_yolox,
    preprocess_yolox,
    validate_session_contract,
)
from .runtime_workflow import workspace_path

METRIC_KEYS = ("f1", "ap50", "ap50_95", "precision", "recall")
SETTINGS = {
    "resolution": 640,
    "score_floor": 0.001,
    "nms_iou": 0.65,
    "max_detections": 100,
    "confidence_threshold": 0.25,
    "iou_threshold": 0.50,
    "graph_decoding": False,
    "preprocessing": "BGR;top-left letterbox;padding=114;FP32 0..255",
}
MODEL_CLASSES = {"pretrained": (80, 32), "fine_tuned": (1, 0)}


def image_path(dataset_dir: Path, split: str, image: dict) -> Path:
    """
    Resolve nested COCO image names without permitting paths outside the split.
    """
    root = (dataset_dir / "images" / split).resolve()
    name = Path(image["file_name"])
    path = (root / name).resolve()
    if name.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Image path escapes {split}: {name}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _prepare_image(dataset_dir: Path, image: dict) -> ImageTransform:
    """
    Load and validate one test image, then apply the fixed CPU preprocessing.
    """
    with Image.open(image_path(dataset_dir, "test", image)) as opened:
        if opened.size != (image["width"], image["height"]):
            raise ValueError(f"Image dimensions differ: {image['file_name']}")
        return preprocess_yolox(opened, 640, 640)


def _prepared_images(
    dataset_dir: Path,
    images: Iterable[dict],
    *,
    num_workers: int,
    prefetch: int,
) -> Iterator[tuple[dict, ImageTransform]]:
    """
    Yield images in order while preparing a bounded number ahead on CPU threads.

    Prefetch limits queued or running preparations beyond the current image.
    Close this iterator on early exit to cancel queued work and join workers.
    """
    if num_workers == 0:
        for image in images:
            yield image, _prepare_image(dataset_dir, image)
        return

    source = iter(images)
    pending: deque[tuple[dict, Future[ImageTransform]]] = deque()
    executor = ThreadPoolExecutor(
        max_workers=num_workers, thread_name_prefix="onnx-image-loader"
    )
    try:
        for image in islice(source, prefetch):
            pending.append((image, executor.submit(_prepare_image, dataset_dir, image)))
        while pending:
            image, future = pending.popleft()
            transform = future.result()
            upcoming = next(source, None)
            if upcoming is not None:
                pending.append(
                    (upcoming, executor.submit(_prepare_image, dataset_dir, upcoming))
                )
            yield image, transform
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def describe_dataset(dataset_dir: Path, source_version: str) -> dict:
    """
    Verify an image export's version, frame membership, and content fingerprint.
    """
    dataset_dir = workspace_path(dataset_dir)
    sidecar_path = dataset_dir / "metadata/video_frames.json"
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Missing {sidecar_path}; prepare a COCO image export first"
        )
    sidecar = read_json(sidecar_path)
    expected_version = "v" + source_version.removeprefix("v")
    if (
        sidecar["source_dataset"] != "basketball_videos"
        or sidecar["source_version"] != expected_version
    ):
        raise ValueError(
            "COCO export source dataset/version differs from configuration"
        )
    categories = None
    annotations, splits, image_hashes = {}, {}, {}
    videos_by_split = {}
    frame_keys = set()
    for split in ("train", "val", "test"):
        annotation_path = dataset_dir / "annotations" / f"instances_{split}.json"
        coco = read_json(annotation_path)
        if categories is None:
            categories = coco["categories"]
        if (
            coco["categories"] != categories
            or len(categories) != 1
            or categories[0]["name"] != "basketball"
        ):
            raise ValueError(
                "Expected one consistent basketball category in all splits"
            )
        ids = {image["id"] for image in coco["images"]}
        if not ids or len(ids) != len(coco["images"]):
            raise ValueError(f"{split} needs nonempty, unique image IDs")
        frames = [row for row in sidecar["frames"] if row["split"] == split]
        if len(frames) != len(ids) or {row["image_id"] for row in frames} != ids:
            raise ValueError(f"{split} frame provenance does not cover its images")
        videos_by_split[split] = {row["video_id"] for row in frames}
        images_by_id = {image["id"]: image for image in coco["images"]}
        for row in frames:
            expected_name = f"{row['video_id']}/frame_{row['frame_index']:06d}.png"
            if images_by_id[row["image_id"]]["file_name"] != expected_name:
                raise ValueError(f"{split} image name differs from frame provenance")
            key = (row["video_id"], row["frame_index"])
            if key in frame_keys:
                raise ValueError(f"Repeated source frame: {key}")
            frame_keys.add(key)
        if any(
            row["image_id"] not in ids or row["category_id"] != categories[0]["id"]
            for row in coco["annotations"]
        ):
            raise ValueError(f"Invalid {split} annotation references")
        positives = {row["image_id"] for row in coco["annotations"]}
        splits[split] = {
            "images": len(ids),
            "boxes": len(coco["annotations"]),
            "backgrounds": len(ids - positives),
        }
        annotations[split] = file_digest(annotation_path)
        print(f"Checking {split}: {len(ids):,} image files", flush=True)
        image_hashes[split] = [
            [image["id"], file_digest(image_path(dataset_dir, split, image))]
            for image in sorted(coco["images"], key=lambda row: row["id"])
        ]
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if videos_by_split[first] & videos_by_split[second]:
            raise ValueError(f"Source videos overlap between {first} and {second}")
    return {
        "source_version": expected_version,
        "source_annotation_sha256": sidecar["source_annotation_sha256"],
        "annotation_sha256": annotations,
        "category_id": categories[0]["id"],
        "splits": splits,
        "source_videos": {
            split: sorted(videos) for split, videos in videos_by_split.items()
        },
        "fingerprint": json_digest(
            {
                "annotations": annotations,
                "images": image_hashes,
                "frame_metadata": file_digest(sidecar_path),
            }
        ),
    }


def create_session(path: Path, num_classes: int, device: str):
    """
    Open a CPU, CUDA, or Apple CoreML session and validate its class count.

    The mps device selects CoreML CPU/GPU execution with unsupported ONNX
    operators assigned to CPU. ONNX Runtime has no PyTorch MPS provider.
    """
    import onnxruntime as ort

    if device not in {"cpu", "cuda", "mps", "coreml"}:
        raise ValueError("ONNX device must be 'cpu', 'cuda', 'mps', or 'coreml'")
    providers: list[str | tuple[str, dict[str, str]]] = ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "CUDAExecutionProvider is unavailable in this environment"
            )
        ort.preload_dlls(directory="")
        providers.insert(0, "CUDAExecutionProvider")
    elif device in {"mps", "coreml"}:
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "CoreMLExecutionProvider is unavailable in this environment; "
                "use device='cpu' for CPU evaluation"
            )
        providers.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "CPUAndGPU",
                    "RequireStaticInputShapes": "1",
                },
            ),
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=providers)
    session.disable_fallback()
    requested = providers[0] if isinstance(providers[0], str) else providers[0][0]
    if session.get_providers()[0] != requested:
        raise RuntimeError(f"Requested {requested}, got {session.get_providers()}")
    contract = validate_session_contract(
        session, ModelFamilies.YOLOX, num_classes=num_classes
    )
    if (contract.input_height, contract.input_width) != (640, 640):
        raise ValueError("This comparison requires 640 x 640 ONNX inputs")
    return session, contract


def decode_target(raw: np.ndarray, transform, category_id: int, target_index: int):
    """
    Select the target score channel before the existing one-class decoder and NMS.
    """
    if raw.ndim != 3 or not 0 <= target_index < raw.shape[2] - 5:
        raise ValueError("Target index is outside the YOLOX class channels")
    target_output = raw[:, :, [0, 1, 2, 3, 4, 5 + target_index]]
    return decode_yolox(
        target_output,
        transform,
        [category_id],
        score_threshold=SETTINGS["score_floor"],
        nms_threshold=SETTINGS["nms_iou"],
        max_detections=SETTINGS["max_detections"],
    )


def load_export_manifest(path: Path, dataset: dict) -> dict:
    """
    Reject changed graphs, failed parity, or a different dataset/protocol.
    """
    path = workspace_path(path)
    manifest = read_json(path)
    state = manifest.get("model_state")
    if (
        manifest.get("schema_version") != 1
        or state not in MODEL_CLASSES
        or manifest.get("workflow") != "yolox_nano_basketball_videos"
        or manifest.get("status") != "completed"
        or not manifest.get("parity", {}).get("passed")
    ):
        raise ValueError(f"Expected a completed, parity-checked export: {path}")
    if manifest["dataset"] != dataset or manifest["settings"] != SETTINGS:
        raise ValueError("Export dataset or inference protocol differs")
    if (manifest["num_classes"], manifest["target_index"]) != MODEL_CLASSES[state]:
        raise ValueError("Unexpected model class contract")
    graph = path.parent / manifest["onnx"]["path"]
    if file_digest(graph) != manifest["onnx"]["sha256"]:
        raise ValueError(f"ONNX checksum differs: {graph}")
    checkpoint = Path(manifest["checkpoint"]["path"])
    if (
        checkpoint.is_file()
        and file_digest(checkpoint) != manifest["checkpoint"]["sha256"]
    ):
        raise ValueError(f"Checkpoint checksum differs: {checkpoint}")
    if (
        state == "pretrained"
        and manifest["pretrained_sha256"] != manifest["checkpoint"]["sha256"]
    ):
        raise ValueError("Baseline must use the unchanged pretrained checkpoint")
    return manifest


def evaluate_export(
    manifest_path: Path,
    dataset_dir: Path,
    dataset: dict,
    output_dir: Path,
    *,
    device: str = "cpu",
    max_images: int | None = None,
    num_workers: int = 4,
    prefetch: int = 4,
) -> dict:
    """
    Infer a complete test split, or an explicitly marked development subset.

    Prepare images with CPU workers and bounded lookahead; inference stays in
    order on the calling thread. Set num_workers=0 for serial preparation.
    """
    import onnxruntime as ort

    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if type(prefetch) is not int or prefetch < 1:
        raise ValueError("prefetch must be a positive integer")
    manifest_path = workspace_path(manifest_path)
    dataset_dir, output_dir = workspace_path(dataset_dir), workspace_path(output_dir)
    manifest = load_export_manifest(manifest_path, dataset)
    state = manifest["model_state"]
    destination = output_dir / state
    destination.mkdir(parents=True, exist_ok=True)
    annotation_path = dataset_dir / "annotations/instances_test.json"
    coco = read_json(annotation_path)
    if file_digest(annotation_path) != dataset["annotation_sha256"]["test"]:
        raise ValueError("Test annotations changed after dataset inspection")
    images = sorted(coco["images"], key=lambda row: row["id"])
    smoke = max_images is not None
    if smoke:
        if type(max_images) is not int or max_images < 1:
            raise ValueError("max_images must be a positive integer or None")
        images = images[:max_images]
        ids = {image["id"] for image in images}
        coco = {
            **coco,
            "images": images,
            "annotations": [
                row for row in coco["annotations"] if row["image_id"] in ids
            ],
        }
        annotation_path = destination / "smoke_instances_test.json"
        write_json(annotation_path, coco)
    graph = manifest_path.parent / manifest["onnx"]["path"]
    session, contract = create_session(graph, manifest["num_classes"], device)
    configuration = {
        "dataset": dataset,
        "settings": SETTINGS,
        "model_state": state,
        "onnx_sha256": manifest["onnx"]["sha256"],
        "device": device,
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "pretrained_sha256": manifest["pretrained_sha256"],
        "providers": session.get_providers(),
        "onnxruntime": ort.__version__,
        "image_ids": [image["id"] for image in images],
        "smoke_run": smoke,
    }
    identity = json_digest(configuration)
    artifact_path = destination / "predictions.json"
    if artifact_path.is_file():
        artifact = read_prediction_artifact(
            artifact_path, annotation_path, allow_smoke=smoke
        )
        if (
            artifact["metadata"].get("evaluation_identity") != identity
            or artifact["metadata"].get("processed_image_ids")
            != configuration["image_ids"]
        ):
            raise ValueError("Saved predictions differ; choose a new output directory")
        predictions = artifact["predictions"]
        print(f"Reusing verified {state} predictions: {artifact_path}")
    else:
        write_json(destination / "configuration.json", configuration)
        predictions = []
        with closing(
            _prepared_images(
                dataset_dir, images, num_workers=num_workers, prefetch=prefetch
            )
        ) as prepared:
            for index, (image, transform) in enumerate(prepared, 1):
                raw = session.run(None, {contract.input_name: transform.tensor})[0]
                detections = decode_target(
                    raw, transform, dataset["category_id"], manifest["target_index"]
                )
                predictions.extend(
                    {"image_id": image["id"], **detection.as_coco()}
                    for detection in detections
                )
                if index == 1 or index % 250 == 0 or index == len(images):
                    print(f"{state}: {index:,}/{len(images):,} test images", flush=True)
        # Publish only after every selected image, including negatives, succeeds.
        write_prediction_artifact(
            artifact_path,
            annotation_path,
            predictions,
            metadata={
                "model": f"yolox_nano_{state}",
                "split": "test",
                "run_dir": str(manifest_path.parent),
                "checkpoint": manifest["checkpoint"]["path"],
                "checkpoint_sha256": manifest["checkpoint"]["sha256"],
                "resolution": 640,
                "smoke_run": smoke,
                "postprocessing": SETTINGS,
                "evaluation_identity": identity,
                "onnx_sha256": manifest["onnx"]["sha256"],
                "processed_image_ids": configuration["image_ids"],
            },
        )
    metrics = evaluate_predictions(
        annotation_path,
        predictions,
        score_floor=SETTINGS["score_floor"],
        confidence_threshold=SETTINGS["confidence_threshold"],
        iou_threshold=SETTINGS["iou_threshold"],
    )
    result = {
        **configuration,
        "manifest": str(manifest_path),
        "pretrained_sha256": manifest["pretrained_sha256"],
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "predictions": str(artifact_path),
        "metrics": {key: metrics[key] for key in METRIC_KEYS},
    }
    write_json(destination / "metrics.json", result)
    return result


def write_comparison(pretrained: dict, fine_tuned: dict, output_dir: Path):
    """
    Save the five-metric table and signed changes for compatible full test runs.
    """
    if (
        pretrained["model_state"] != "pretrained"
        or fine_tuned["model_state"] != "fine_tuned"
    ):
        raise ValueError("Comparison requires the pretrained and fine_tuned models")
    if pretrained["smoke_run"] or fine_tuned["smoke_run"]:
        raise ValueError("Smoke results cannot enter the full test comparison")
    for key in (
        "dataset",
        "settings",
        "image_ids",
        "providers",
        "onnxruntime",
        "pretrained_sha256",
    ):
        if pretrained[key] != fine_tuned[key]:
            raise ValueError(f"Compared results differ in {key}")
    expected_count = pretrained["dataset"]["splits"]["test"]["images"]
    if len(pretrained["image_ids"]) != expected_count or pretrained[
        "image_ids"
    ] != sorted(set(pretrained["image_ids"])):
        raise ValueError("Comparison requires complete test image coverage")
    rows = [
        {
            "model": "COCO-pretrained (sports ball -> basketball)",
            **pretrained["metrics"],
        },
        {"model": "Fine-tuned on basketball videos", **fine_tuned["metrics"]},
        {
            "model": "Change (fine-tuned minus pretrained)",
            **{
                key: (
                    fine_tuned["metrics"][key] - pretrained["metrics"][key]
                    if pretrained["metrics"][key] is not None
                    and fine_tuned["metrics"][key] is not None
                    else None
                )
                for key in METRIC_KEYS
            },
        },
    ]
    table = pd.DataFrame(rows, columns=["model", *METRIC_KEYS])
    delta = rows[-1]["f1"]
    direction = (
        "improved" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
    )
    summary = (
        f"F1 {direction}; signed change: {100 * delta:+.2f} percentage points. "
        f"Precision changed by {100 * rows[-1]['precision']:+.2f} points and "
        f"recall by {100 * rows[-1]['recall']:+.2f} points."
    )
    lines = [
        "# YOLOX Nano basketball-video ONNX comparison",
        "",
        "| Model | F1 | AP50 | AP50-95 | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = [
            "n/a" if row[key] is None else f"{row[key]:.4f}" for key in METRIC_KEYS
        ]
        lines.append("| " + " | ".join([row["model"], *values]) + " |")
    lines.extend(
        [
            "",
            summary,
            "",
            "Metrics use the 0-1 scale; deltas are absolute differences.",
            f"Dataset: {pretrained['dataset']['source_version']}; "
            f"test images: {expected_count:,}; providers: {pretrained['providers']}.",
            "Both graphs use 640 x 640 FP32 inputs; confidence 0.25, matching IoU "
            "0.50, NMS IoU 0.65, and AP score floor 0.001.",
            f"Pretrained checkpoint SHA256: {pretrained['checkpoint_sha256']}.",
            f"Fine-tuned checkpoint SHA256: {fine_tuned['checkpoint_sha256']}.",
            "Checkpoint selection used validation AP50-95. Test frames come from "
            f"{len(pretrained['dataset']['source_videos']['test'])} held-out videos "
            "and are temporally correlated; these results "
            "describe this video set.",
        ]
    )
    output_dir = workspace_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "comparison.csv", index=False)
    write_json(
        output_dir / "comparison.json",
        {
            "pretrained": pretrained,
            "fine_tuned": fine_tuned,
            "rows": rows,
            "summary": summary,
        },
    )
    report = "\n".join(lines) + "\n"
    (output_dir / "comparison.md").write_text(report, encoding="utf-8")
    return table, report


def write_prediction_examples(
    pretrained: dict,
    fine_tuned: dict,
    dataset_dir: Path,
    output_dir: Path,
    *,
    num_examples: int = 6,
    image_ids: Iterable[int] | None = None,
) -> list[Path]:
    """
    Save paired, color-coded source-image previews from verified predictions.

    Default frames are evenly spaced in evaluated image-ID order, independently
    of model scores. Both panels use the evaluation confidence threshold and
    include dashed ground truth. Smoke examples remain explicitly labeled.
    Save bbox_summary.csv for all evaluated images and bbox_counts.csv for the
    displayed examples, using the same matching rule as the reported metrics.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Rectangle

    if type(num_examples) is not int or num_examples < 1:
        raise ValueError("num_examples must be a positive integer")
    states = pretrained["model_state"], fine_tuned["model_state"]
    if states != ("pretrained", "fine_tuned"):
        raise ValueError("Examples require pretrained and fine_tuned results")
    for key in ("dataset", "settings", "image_ids", "smoke_run"):
        if pretrained[key] != fine_tuned[key]:
            raise ValueError(f"Example results differ in {key}")
    available = pretrained["image_ids"]
    if image_ids is None:
        indices = np.linspace(0, len(available) - 1, min(num_examples, len(available)))
        selected = [available[int(index)] for index in indices]
    else:
        selected = list(image_ids)
    if (
        not selected
        or len(selected) != len(set(selected))
        or not set(selected).issubset(available)
    ):
        raise ValueError("Example image IDs must be unique evaluated image IDs")

    dataset_dir, output_dir = workspace_path(dataset_dir), workspace_path(output_dir)
    annotation_path = dataset_dir / "annotations/instances_test.json"
    test_digest = pretrained["dataset"]["annotation_sha256"]["test"]
    if file_digest(annotation_path) != test_digest:
        raise ValueError("Test annotations changed after evaluation")
    coco = read_json(annotation_path)
    images = {image["id"]: image for image in coco["images"]}
    ground_truth = defaultdict(list)
    for annotation in coco["annotations"]:
        ground_truth[annotation["image_id"]].append(annotation)
    confidence = pretrained["settings"]["confidence_threshold"]
    predictions = []
    for result in (pretrained, fine_tuned):
        artifact_path = workspace_path(Path(result["predictions"]))
        source_annotations = (
            artifact_path.parent / "smoke_instances_test.json"
            if result["smoke_run"]
            else annotation_path
        )
        artifact = read_prediction_artifact(
            artifact_path, source_annotations, allow_smoke=result["smoke_run"]
        )
        if (
            artifact["image_ids"] != available
            or artifact["metadata"].get("onnx_sha256") != result["onnx_sha256"]
            or artifact["metadata"]["postprocessing"] != result["settings"]
        ):
            raise ValueError("Saved predictions differ from the evaluated results")
        grouped = defaultdict(list)
        for prediction in artifact["predictions"]:
            if prediction["score"] >= confidence:
                grouped[prediction["image_id"]].append(prediction)
        for image_id, rows in grouped.items():
            grouped[image_id] = sorted(rows, key=lambda row: -row["score"])[
                :result["settings"]["max_detections"]
            ]
        predictions.append(grouped)

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = ("COCO-pretrained", "Fine-tuned")
    colors = ("#0072B2", "#D55E00")
    ground_truth_color = "#2CA02C"
    counts_by_model = [
        {
            image_id: match_prediction_counts(
                ground_truth[image_id], grouped[image_id],
                iou_threshold=pretrained["settings"]["iou_threshold"],
            )
            for image_id in available
        }
        for grouped in predictions
    ]
    count_keys = (
        "ground_truth", "predicted", "true_positives", "false_positives",
        "false_negatives",
    )
    summary = [
        {
            "model": label,
            "images": len(available),
            **{
                key: sum(row[key] for row in counts.values())
                for key in count_keys
            },
        }
        for label, counts in zip(labels, counts_by_model, strict=True)
    ]
    example_counts = [
        {
            "image_id": image_id,
            "file_name": images[image_id]["file_name"],
            "model": label,
            **counts[image_id],
        }
        for image_id in selected
        for label, counts in zip(labels, counts_by_model, strict=True)
    ]
    pd.DataFrame(summary).to_csv(output_dir / "bbox_summary.csv", index=False)
    pd.DataFrame(example_counts).to_csv(output_dir / "bbox_counts.csv", index=False)
    paths = []
    for image_id in selected:
        info = images[image_id]
        with Image.open(image_path(dataset_dir, "test", info)) as opened:
            if opened.size != (info["width"], info["height"]):
                raise ValueError(f"Image dimensions differ: {info['file_name']}")
            image = opened.convert("RGB")
        figure = Figure(figsize=(14, 5.2))
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        panels = zip(axes, labels, colors, predictions, strict=True)
        for axis, label, color, grouped in panels:
            axis.imshow(image)
            for target in ground_truth[image_id]:
                x, y, width, height = target["bbox"]
                axis.add_patch(
                    Rectangle(
                        (x, y), width, height, fill=False,
                        edgecolor=ground_truth_color, linewidth=1.5, linestyle="--",
                    )
                )
            rows = grouped[image_id]
            for row in rows:
                x, y, width, height = row["bbox"]
                axis.add_patch(
                    Rectangle(
                        (x, y), width, height, fill=False,
                        edgecolor=color, linewidth=2.2,
                    )
                )
                axis.text(
                    x,
                    max(20, y - 5),
                    f"{row['score']:.2f}",
                    color="white",
                    fontsize=9,
                    bbox={"facecolor": color, "edgecolor": "none", "pad": 2},
                )
            axis.set_title(f"{label}: {len(rows)} box(es)", color=color)
            axis.axis("off")
        prefix = "SMOKE · " if pretrained["smoke_run"] else ""
        figure.suptitle(f"{prefix}Test image {image_id}: {info['file_name']}")
        figure.legend(
            handles=[
                Patch(facecolor="none", edgecolor=colors[0], label=labels[0]),
                Patch(facecolor="none", edgecolor=colors[1], label=labels[1]),
                Patch(
                    facecolor="none", edgecolor=ground_truth_color,
                    linestyle="--", label="Ground truth",
                ),
            ],
            loc="lower center",
            ncol=3,
            frameon=False,
            title=f"Basketball predictions · confidence ≥ {confidence:.2f}",
        )
        figure.tight_layout(rect=(0, 0.12, 1, 0.94))
        path = output_dir / f"image_{image_id}.png"
        figure.savefig(path, dpi=140)
        figure.clear()
        paths.append(path)
    return paths
