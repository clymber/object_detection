# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags
#     notebook_metadata_filter: jupytext,title,authors,-kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # Basketball Model Comparison
#
# This notebook consumes immutable evaluation bundles below
# `OUTPUT_ROOT/evaluation/basketball_large_dataset/`. It does not load model
# frameworks, start producer processes, run inference, train, or require a GPU.
# It compares YOLO11n, YOLOX Tiny, YOLOX Nano, RF-DETR Small, and RF-DETR Nano
# v1.11 (trained in nb04.04), then RF-DETR v1.12 Nano and Large (nb06.01/02).
# Missing models remain unavailable until their owning project finishes or
# recovers a new-protocol full run and publishes its bundle.

# %%
from __future__ import annotations

from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

from detection_evaluation import (
	discover_bundles,
	write_bundle_comparisons,
)
from detection_evaluation.config import DATA_ROOT, OUTPUT_ROOT, WORKSPACE_ROOT

# %% [markdown]
# ## Comparison settings
#
# Leave a model out of `RUN_SELECTIONS` to select its newest compatible full
# bundle by protocol creation time and run name. Set a value to a run name or
# absolute bundle directory to require that exact published bundle. Explicit
# missing, smoke, truncated, or invalid selections raise instead of falling
# back to another run.

# %%
RUN_SELECTIONS: dict[str, str | Path] = {
	# "yolo11n": "yolo11n_20260919T120000",
	# "yolox_tiny": "yolox_tiny_20260919T130000",
	# "yolox_nano": "yolox_nano_20260919T140000",
	# "rfdetr_small": "rfdetr_small_20260919T150000",
	# "rfdetr_nano": "rfdetr_nano_20261116T115819",
}
SOURCE_DATASET = DATA_ROOT / "composed" / "basketball-v0.1" / "coco"
REPORT_DIR = OUTPUT_ROOT / "comparisons" / "basketball_large_dataset"
ANNOTATIONS = {
	split: SOURCE_DATASET / "annotations" / f"instances_{split}.json"
	for split in ("val", "test")
}
# %% [markdown]
# ## Discover and validate bundles
#
# Each candidate is read once through the Stage 3 reader. The consumer verifies
# the immutable generation, hashes, model and split mapping, selected checkpoint,
# resolution, parameter count, training summary, and canonical source identity
# before comparison. Smoke and truncated candidates are excluded automatically.

# %%
selections = discover_bundles(
    OUTPUT_ROOT, selections=RUN_SELECTIONS,
    source_notebook_prefixes={
        "rfdetr_small": "nb04.02",
        "rfdetr_nano": "nb04.04",
    },
)
selection_rows = []
for model, selection in selections.items():
	details = selection.report_details()
	summary = details.get("training_summary", {})
	selection_rows.append(
		{
			"model": model,
			"bundle_dir": (
				Path(details["bundle_dir"]).relative_to(WORKSPACE_ROOT)
				if details.get("bundle_dir")
				else None
			),
			"parameters": details.get("parameter_count"),
			"completed_epochs": summary.get("completed_epochs"),
			"training_hours": summary.get("total_hours"),
		}
	)
with pd.option_context("display.max_colwidth", None):
	display(pd.DataFrame(selection_rows))

# %% [markdown]
# ## Recompute validation and held-out metrics
#
# Both reports use the shared COCO evaluator. AP uses a score floor of 0.001;
# precision, recall, F1, and negative-image error measures use confidence 0.25
# and IoU 0.50. Inference timings are compared only when their benchmark
# protocol, host, accelerator, image sequence, and settings match the first
# available benchmark in model order. Incompatible timings are left unavailable
# with a reason in the inference report; accuracy and training remain included.

# %%
reports = write_bundle_comparisons(
	selections, ANNOTATIONS, REPORT_DIR, omit_incompatible_timings=True
)
for split, report in reports.items():
	display_report = report.copy()
	for column in ("run_dir", "checkpoint"):
		if column in display_report:
			display_report[column] = display_report[column].map(
				lambda value: Path(value).relative_to(WORKSPACE_ROOT)
				if pd.notna(value)
				else value
			)
	display(Markdown(f"## {split.title()} metrics"))
	with pd.option_context("display.max_colwidth", None):
		display(display_report)

# %% [markdown]
# ## Saved reports and interpretation
#
# The report directory contains the selected bundle provenance plus metric,
# inference, and training CSV/JSON/Markdown views for both splits. Training
# totals are derived only from finalized monotonic attempts; unavailable timing
# remains unavailable rather than being reconstructed.

# %%
for name in ("selection", "metrics_test", "inference_test", "training_test"):
	report_path = REPORT_DIR / f"{name}.md"
	if report_path.is_file():
		report_text = report_path.read_text().replace(f"{WORKSPACE_ROOT}/", "")
		display(Markdown(report_text))

# %% [markdown]
# ## RF-DETR v1.11 vs v1.12; v1.12 Nano vs Large
#
# Select the newest published full nb06.01/02 bundles independently of nb04.
# Missing bundles remain unavailable; publish them from the owning RF-DETR project.
# Exact selections accept run names or absolute bundle directories, as above.
#
# The new runs use basketball-v0.1.1. Its train/validation annotations match v0.1,
# but its test set removes one annotation. Compare validation metrics to assess
# the version change; test deltas also reflect that annotation correction.
# Nano uses 640 x 640 and Large 704 x 704, so size comparisons include resolution.

# %%
RFDETR_1_12_RUN_SELECTIONS: dict[str, str | Path] = {}
SOURCE_DATASET_1_12 = DATA_ROOT / "composed" / "basketball-v0.1.1" / "coco"
selections_1_12 = discover_bundles(
    OUTPUT_ROOT, models=("rfdetr_nano", "rfdetr_large"),
    selections=RFDETR_1_12_RUN_SELECTIONS,
    source_notebook_prefixes={
        "rfdetr_nano": "nb06.01",
        "rfdetr_large": "nb06.02",
    },
)
reports_1_12 = write_bundle_comparisons(
    selections_1_12,
    {split: SOURCE_DATASET_1_12 / "annotations" / f"instances_{split}.json"
     for split in ("val", "test")},
    REPORT_DIR / "rfdetr_v1_12", omit_incompatible_timings=True,
)
for split in ("val", "test"):
    version_comparison = pd.concat([
        reports[split].assign(
            rfdetr_version=reports[split]["model"].map({
                model: (selection.bundle[f"{split}_predictions"]["metadata"].get(
                    "rfdetr_version", "unknown") if selection.bundle else "1.11")
                for model, selection in selections.items() if model.startswith("rfdetr")}),
            dataset="basketball-v0.1"),
        reports_1_12[split].assign(
            rfdetr_version=reports_1_12[split]["model"].map({
                model: (selection.bundle[f"{split}_predictions"]["metadata"].get(
                    "rfdetr_version", "unknown") if selection.bundle else "1.12")
                for model, selection in selections_1_12.items()}),
            dataset="basketball-v0.1.1"),
    ], ignore_index=True)
    version_comparison.to_csv(REPORT_DIR / f"comparison_versions_{split}.csv", index=False)
    display(Markdown(f"### {split.title()}: versions and model sizes"))
    display(version_comparison.reindex(columns=[
        "model", "rfdetr_version", "dataset", "status", "resolution", "parameters",
        "ap50", "ap50_95", "precision", "recall", "f1", "training_total_hours",
    ]))
