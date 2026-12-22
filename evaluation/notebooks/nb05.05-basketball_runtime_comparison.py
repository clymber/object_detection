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
# # Basketball runtime comparison
#
# Recompute accuracy from saved full-split artifacts, without loading model
# frameworks or running inference. Failed or incomplete export results remain visible.
# Use the object-detection-evaluation kernel. Host timing groups must match
# before comparing latency. They do not measure iPhone performance.
# Compare RF-DETR v1.11 Nano with v1.12 Nano, then v1.12 Nano with Large.

# %%
from pathlib import Path

import pandas as pd
from detection_common import configure_stdio_relative_path
from detection_common.utils.json_io import read_json
from IPython.display import Markdown, display

from detection_evaluation.config import DATA_ROOT, OUTPUT_ROOT, WORKSPACE_ROOT
from detection_evaluation.runtime_comparison import compare_runtime_results

configure_stdio_relative_path(WORKSPACE_ROOT)

# %% [markdown]
# ## Selections
#
# Empty mappings select the latest completed run, then its saved export result.
# RUN_SELECTIONS maps model names to exact run paths. EXPORT_SELECTIONS maps model
# names to exact model_manifest.json paths and derives their source run. Both
# overrides must agree when supplied together. Invalid overrides raise.

# %%
RUNS_DIR = OUTPUT_ROOT / "runs" / "basketball"
RUN_SELECTIONS = {}
EXPORT_SELECTIONS = {}
DATASET_DIR = DATA_ROOT / "composed" / "basketball-v0.1" / "coco"
COMPARISON_DIR = OUTPUT_ROOT / "comparisons" / "basketball_runtime"

# %%
comparison = compare_runtime_results(
    runs_dir=RUNS_DIR, dataset_dir=DATASET_DIR,
    output_dir=COMPARISON_DIR,
    run_selections=RUN_SELECTIONS, export_selections=EXPORT_SELECTIONS,
    models=("rfdetr_small", "rfdetr_nano", "yolox_nano"),
)
display(comparison["table"])
print(f"CSV: {comparison['csv_path']}")
print(f"JSON: {comparison['json_path']}")
print(f"Markdown: {comparison['markdown_path']}")

# %% [markdown]
# accepted=False retains failed, incomplete or parity-failed configurations as
# diagnostic evidence. Unavailable measurements have no invented ranking.

# %% [markdown]
# ## RF-DETR v1.12 Nano and Large
#
# Read nb06.01/02 runs from their separate directory and validate against v0.1.1.
# Missing runs or export results remain unavailable. Exact selections work as above.
# Train/validation annotations match v0.1; v0.1.1 corrects one test annotation,
# so cross-version test differences cannot establish a version-only improvement.
# Nano uses 640 x 640; Large uses 704 x 704. Runtime deltas remain relative to
# each model's checkpoint reference. Compare latency only within a timing group;
# groups match across versions only when their saved host/pixel protocols match.

# %%
RFDETR_1_12_RUN_SELECTIONS = {}
RFDETR_1_12_EXPORT_SELECTIONS = {}
comparison_1_12 = compare_runtime_results(
    runs_dir=RUNS_DIR / "rfdetr_v1_12",
    dataset_dir=DATA_ROOT / "composed" / "basketball-v0.1.1" / "coco",
    output_dir=COMPARISON_DIR / "rfdetr_v1_12",
    run_selections=RFDETR_1_12_RUN_SELECTIONS,
    export_selections=RFDETR_1_12_EXPORT_SELECTIONS,
    models=("rfdetr_nano", "rfdetr_large"),
)
tables = []
timing_groups = []
for result, dataset, versions in (
    (comparison, "basketball-v0.1", {"rfdetr_small": "1.11", "rfdetr_nano": "1.11"}),
    (comparison_1_12, "basketball-v0.1.1", {"rfdetr_nano": "1.12", "rfdetr_large": "1.12"}),
):
    table = result["table"].copy()
    versions = {**versions, **{
        selection["model"]: read_json(
            Path(selection["run_dir"]) / "run_config.json"
        ).get("rfdetr_version", "unknown")
        for selection in result["selections"]
        if selection["model"].startswith("rfdetr") and selection["run_dir"]
    }}
    table["rfdetr_version"] = table["model"].map(versions)
    table["dataset"] = dataset
    group_mapping = {}
    for local_group, signature in enumerate(
        read_json(result["json_path"])["timing_groups"], start=1
    ):
        if signature not in timing_groups:
            timing_groups.append(signature)
        group_mapping[local_group] = timing_groups.index(signature) + 1
    if "timing_group" in table:
        table["timing_group"] = table["timing_group"].map(group_mapping)
    tables.append(table)
version_comparison = pd.concat(tables, ignore_index=True)
version_csv = COMPARISON_DIR / "runtime_comparison_versions.csv"
version_comparison.to_csv(version_csv, index=False)
display(Markdown("### Versions and model sizes"))
display(version_comparison.reindex(columns=[
    "model", "rfdetr_version", "dataset", "runtime", "split", "status", "accepted",
    "resolution", "ap50_95", "delta_ap50_95", "mean_ms", "timing_group",
]))
print(f"Combined CSV: {version_csv}")
