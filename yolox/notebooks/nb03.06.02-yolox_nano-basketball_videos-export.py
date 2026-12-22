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
# # Export pretrained and fine-tuned YOLOX Nano to ONNX
#
# Use the `object-detection-yolox` kernel. Following `nb03.03.02`, export fresh
# CPU/FP32 model instances and check validation-image parity before evaluation.
# Both graphs use static batch 1 and 640 × 640 inputs, with external decoding.
#
# Run this notebook first with `RUN_DIR=None` to obtain the official baseline.
# After training with `nb03.06.01`, set its exact `RUN_DIR` and run again.
# Valid unchanged exports are reused. This notebook exports ONNX only.

# %%
from pathlib import Path

import pandas as pd
from detection_common import configure_stdio_relative_path
from detection_common.utils.json_io import read_json
from detection_evaluation.onnx_finetuning_comparison import describe_dataset
from detection_evaluation.runtime_workflow import workspace_path
from IPython.display import display

from yolox_pipeline.config import DATA_ROOT, OUTPUT_ROOT, WORKSPACE_ROOT
from yolox_pipeline.video_finetuning import export_fine_tuned, export_pretrained

configure_stdio_relative_path(WORKSPACE_ROOT)

# %% [markdown]
# ## Configure and verify inputs
#
# Use the same prepared COCO image export and source version as training.
# Relative paths resolve from the workspace root. `REEXPORT=True` deliberately
# replaces the selected exports and repeats parity; otherwise verified exports
# are reused. Full completed training is required for the fine-tuned export.

# %%
SOURCE_VERSION = "0.0.23"
DATASET_DIR = DATA_ROOT / "cvat" / "exports" / f"basketball-v{SOURCE_VERSION}" / "coco"
RUN_DIR: Path | None = OUTPUT_ROOT / "runs" / "basketball_videos" / "yolox_nano_20261220T045429"
REEXPORT = False

dataset_dir = workspace_path(DATASET_DIR)
dataset_info = describe_dataset(dataset_dir, SOURCE_VERSION)

# %% [markdown]
# ## Official COCO-pretrained baseline
#
# Keep all 80 pretrained classes, including `sports ball` at index 32. Export
# the same official checkpoint used to initialize fine-tuning, without changing
# its head or training any weights. The evaluator maps only `sports ball` to
# the dataset's basketball category. Re-exporting at 640 × 640 gives both models
# the same input resolution; the upstream downloadable graph uses 416 × 416.

# %%
pretrained_manifest = export_pretrained(dataset_dir, dataset_info, overwrite=REEXPORT)
print(f"PRETRAINED_MANIFEST = Path({str(pretrained_manifest)!r})")

# %% [markdown]
# ## Selected fine-tuned checkpoint
#
# This stage is optional before training. An explicit run is required; it cannot
# accidentally select a checkpoint from an older basketball dataset.

# %%
fine_tuned_manifest = None
if RUN_DIR is not None:
    fine_tuned_manifest = export_fine_tuned(
        workspace_path(RUN_DIR), dataset_dir, dataset_info, overwrite=REEXPORT
    )
    print(f"FINE_TUNED_MANIFEST = Path({str(fine_tuned_manifest)!r})")
else:
    print("Baseline ready. After training, set RUN_DIR above and rerun.")

# %% [markdown]
# ## Review export contracts and parity
#
# Every accepted export passed the graph check and comparison against its own
# PyTorch checkpoint on up to 20 positive and five zero-box validation frames.
# Parity uses the existing box and score tolerances at confidence 0.25.
# Failures raise an error and save diagnostic evidence beside the export report.
# Copy these manifest paths into the `nb05.06` evaluation notebook.

# %%
rows = []
for path in (pretrained_manifest, fine_tuned_manifest):
    if path is None:
        continue
    manifest = read_json(path)
    rows.append(
        {
            "model": manifest["model_state"],
            "classes": manifest["num_classes"],
            "target_index": manifest["target_index"],
            "input": manifest["onnx"]["input_shape"],
            "output": manifest["onnx"]["output_shape"],
            "parity_passed": manifest["parity"]["passed"],
            "manifest": str(path.relative_to(WORKSPACE_ROOT)),
        }
    )
display(pd.DataFrame(rows))
