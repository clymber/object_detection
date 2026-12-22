# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags
#     formats: ipynb,py:percent
#     notebook_metadata_filter: jupytext,title,authors,-kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # YOLOX Nano: pretrained versus fine-tuned ONNX test performance
#
# Use the `object-detection-evaluation` kernel. Run the official baseline first;
# after fine-tuning, provide its export manifest to produce the comparison.
# Inference uses ONNX Runtime, with no model-framework imports.
#
# Report only **F1, AP50, AP50–95, precision, and recall**. The fixed protocol
# uses 640 × 640 inputs, confidence 0.25, matching IoU 0.50, NMS IoU 0.65,
# score floor 0.001 for AP, and at most 100 basketball detections per image.
# AP50–95 averages COCO bounding-box AP over IoU 0.50:0.05:0.95.
# F1 uses pooled test TP/FP/FN rather than averaging per-frame F1.

# %%
import platform
from pathlib import Path

import pandas as pd
from detection_common import configure_stdio_relative_path
from IPython.display import Image as DisplayImage
from IPython.display import Markdown, display

from detection_evaluation.config import DATA_ROOT, OUTPUT_ROOT, WORKSPACE_ROOT
from detection_evaluation.onnx_finetuning_comparison import (
    describe_dataset,
    evaluate_export,
    write_comparison,
    write_prediction_examples,
)
from detection_evaluation.runtime_workflow import workspace_path

configure_stdio_relative_path(WORKSPACE_ROOT)

# %% [markdown]
# ## Configure
#
# Copy manifest paths from `nb03.06.02`. Leave `FINE_TUNED_MANIFEST=None` for
# baseline-only evaluation. Relative paths resolve from the workspace root.
#
# Renku defaults to CUDA and fails clearly if its provider cannot initialize.
# MacBook defaults to `mps`: ONNX Runtime uses CoreML CPU/GPU execution, with
# CPU fallback for unsupported operators. Use `DEVICE="cpu"` for CPU-only runs.
# An unavailable or failed CoreML provider raises; actual providers are recorded.
# Set `MAX_IMAGES=8` for a development inference check;
# smoke artifacts stay separate and cannot enter the full test comparison.
#
# CPU workers prepare upcoming images while the model processes the current one.
# `PREFETCH` limits queued or running preparations ahead of the current image.
# Set `NUM_WORKERS=0` for serial loading. Inference still uses one image per call.
#
# Keep `COMPARISON_NAME` to reuse verified baseline predictions after training.
# Choose a new name when changing the selected run, dataset, or runtime policy.

# %%
SOURCE_VERSION = "0.0.23"
DATASET_DIR = DATA_ROOT / "cvat" / "exports" / f"basketball-v{SOURCE_VERSION}" / "coco"
PRETRAINED_MANIFEST = (
    WORKSPACE_ROOT
    / "models/exports/basketball_videos/yolox_nano"
    / "pretrained/model_manifest.json"
)
FINE_TUNED_MANIFEST: Path | None = (
    WORKSPACE_ROOT
    / "models/exports/basketball_videos/yolox_nano"
    / "yolox_nano_20261220T045429/model_manifest.json"
)
DEVICE = {"Linux": "cuda", "Darwin": "mps"}.get(platform.system(), "cpu")
MAX_IMAGES: int | None = None
NUM_WORKERS = 4
PREFETCH = 4
NUM_EXAMPLES = 32
EXAMPLE_IMAGE_IDS: list[int] | None = [
    37097, 37514, 37931, 38348, 38765,
    39600, 40017, 40852, 41269, 41686,
    41203, 44189, 44607, 45024, 45441,
    45858, 46275, 46693, 48779, 49196
]
COMPARISON_NAME = f"v{SOURCE_VERSION}-{DEVICE}"

# %% [markdown]
# ## Verify the dataset and freeze this execution
#
# Include every reviewed test frame, including reviewed frames without boxes.
# Fingerprints cover annotations, source-frame metadata, and image bytes.
# Keep this held-out split out of checkpoint and threshold selection.

# %%
dataset_dir = workspace_path(DATASET_DIR)
dataset_info = describe_dataset(dataset_dir, SOURCE_VERSION)
output_dir = OUTPUT_ROOT / "evaluation/basketball_videos/yolox_nano" / COMPARISON_NAME
if MAX_IMAGES is not None:
    output_dir = output_dir / f"smoke-{MAX_IMAGES}"
display(pd.DataFrame.from_dict(dataset_info["splits"], orient="index"))
print(f"Results: {output_dir}")

# %% [markdown]
# ## Official pretrained baseline
#
# Evaluate COCO's `sports ball` channel as basketball, before NMS and the top-100
# limit. Other COCO classes cannot suppress or displace basketball detections.
# Both models use objectness × target-class probability as their score.

# %%
pretrained = evaluate_export(
    workspace_path(PRETRAINED_MANIFEST),
    dataset_dir,
    dataset_info,
    output_dir,
    device=DEVICE,
    max_images=MAX_IMAGES,
    num_workers=NUM_WORKERS,
    prefetch=PREFETCH,
)
display(pd.DataFrame([{"model": "COCO-pretrained", **pretrained["metrics"]}]))
print(f"Actual providers: {pretrained['providers']}")

# %% [markdown]
# ## Fine-tuned model and comparison
#
# Once both full evaluations are available, save the table, signed deltas, and
# interpretation as CSV, JSON, and Markdown. Values are on a 0–1 scale;
# `100 × delta` is a change in percentage points. Checkpoint selection used
# validation AP50–95. The two held-out test videos contain correlated frames,
# so these results describe this video set.

# %%
if FINE_TUNED_MANIFEST is None:
    print("Baseline saved. Set FINE_TUNED_MANIFEST after fine-tuning and export.")
else:
    fine_tuned = evaluate_export(
        workspace_path(FINE_TUNED_MANIFEST),
        dataset_dir,
        dataset_info,
        output_dir,
        device=DEVICE,
        max_images=MAX_IMAGES,
        num_workers=NUM_WORKERS,
        prefetch=PREFETCH,
    )
    if MAX_IMAGES is not None:
        display(
            pd.DataFrame(
                [
                    {"model": "pretrained smoke", **pretrained["metrics"]},
                    {"model": "fine-tuned smoke", **fine_tuned["metrics"]},
                ]
            )
        )
        print("Smoke check complete. Set MAX_IMAGES=None for the full comparison.")
    else:
        comparison, report = write_comparison(pretrained, fine_tuned, output_dir)
        display(Markdown(report))
        print(f"Saved comparison: {output_dir / 'comparison.md'}")

# %% [markdown]
# ## Compare predicted bounding boxes
#
# Each pair shows the same test frame: **blue** boxes are COCO-pretrained
# predictions and **orange** boxes are fine-tuned predictions. **Dashed green**
# boxes mark ground truth. Prediction labels show confidence scores; both models
# use the evaluation confidence threshold of **0.25**.
#
# These previews reuse saved predictions. By default, `NUM_EXAMPLES` frames are
# evenly spaced across the evaluated image IDs, independently of model scores.
# Set `EXAMPLE_IMAGE_IDS` to a list of evaluated image IDs to inspect specific
# frames. Images without predictions still appear, so misses remain visible.
# Smoke examples are labeled and stay inside their smoke output directory.
#
# The summary table counts boxes across **all evaluated frames**. Each example
# also has a two-model table: ground-truth boxes, predicted boxes, true positives
# (TP), false positives (FP), and false negatives (FN). Matching uses confidence
# **0.25**, IoU **0.50**, and the same category. Each ground-truth box can match
# once: duplicate or unmatched predictions are FP; unmatched ground truth is FN.

# %%
if FINE_TUNED_MANIFEST is None:
    print("Set FINE_TUNED_MANIFEST to compare predicted bounding boxes.")
else:
    example_paths = write_prediction_examples(
        pretrained,
        fine_tuned,
        dataset_dir,
        output_dir / "prediction_examples",
        num_examples=NUM_EXAMPLES,
        image_ids=EXAMPLE_IMAGE_IDS,
    )
    count_labels = {
        "model": "Model",
        "images": "Images",
        "ground_truth": "Ground truth",
        "predicted": "Predicted",
        "true_positives": "TP",
        "false_positives": "FP",
        "false_negatives": "FN",
    }
    counts_dir = output_dir / "prediction_examples"
    scope = "Smoke subset" if pretrained["smoke_run"] else "Full test split"
    display(Markdown(f"**{scope}: bounding-box counts across all evaluated frames**"))
    display(pd.read_csv(counts_dir / "bbox_summary.csv").rename(columns=count_labels))
    example_counts = pd.read_csv(counts_dir / "bbox_counts.csv")
    examples = zip(
        example_paths, example_counts.groupby("image_id", sort=False), strict=True
    )
    for example_path, (image_id, counts) in examples:
        display(DisplayImage(filename=str(example_path), width=1200))
        display(
            counts.drop(columns=["image_id", "file_name"])
            .rename(columns=count_labels)
            .reset_index(drop=True)
        )
    print(f"Saved examples: {output_dir / 'prediction_examples'}")
