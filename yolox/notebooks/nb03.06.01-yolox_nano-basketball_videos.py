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
# # Fine-tune YOLOX Nano on reviewed basketball-video frames
#
# Use the `object-detection-yolox` kernel. This notebook trains on `train` split and
# selects checkpoint on `val` split. The ONNX test comparison is in
# `evaluation/notebooks/nb05.06-yolox_nano-basketball_videos_comparison.py`.
#
# The target dataset must contain:
# - `annotations/instances_{train,val,test}.json`,
# - `images/<split>/`, and
# - `metadata/video_frames.json`.
#
# The CVAT archive's video annotation JSON files cannot be passed directly to the image
# loader. See `yolox/README.md` for export preparation and the execution order.

# %%
import platform
from pathlib import Path

from dataset_builder import Dataset as VersionedDataset
from detection_common import aligned_print, configure_stdio_relative_path
from detection_common.utils.image import display as display_image
from detection_evaluation.onnx_finetuning_comparison import describe_dataset
from detection_evaluation.runtime_workflow import workspace_path

from yolox_pipeline import producer, yolox
from yolox_pipeline.config import DATA_ROOT, WORKSPACE_ROOT
from yolox_pipeline.video_finetuning import record_training_inputs

configure_stdio_relative_path(WORKSPACE_ROOT)

# %% [markdown]
# ## Configure
#
# Start with one full run at 640 × 640. Set `SMOKE_RUN=True` for two complete
# epochs on the existing deterministic 16/8/8 development subset. Smoke
# checkpoints are excluded from the final export/comparison.
#
# For resume, set `RESUME_RUN_DIR` to the printed absolute run directory and
# retain the original training settings. Relative paths resolve from the
# workspace root. Linux defaults to CUDA and fails if it is unavailable.
# Use `DEVICE="cpu"` for a lightweight Mac smoke run; optional
# `"mps"` uses the existing compatibility path. Full training belongs on Renku.

# %%
SOURCE_VERSION = "0.0.23"
DATASET_DIR = DATA_ROOT / "cvat" / "exports" / f"basketball-v{SOURCE_VERSION}" / "coco"
DEVICE = "cuda" if platform.system() == "Linux" else "mps"
EPOCHS = 8
BATCH_SIZE = 16
SEED = 42
SMOKE_RUN = False
RESUME_RUN_DIR: Path | None = None

# %% [markdown]
# ## Check the uploaded dataset
#
# Check source version, disjoint source videos, reviewed-frame membership, and
# all image checksums. This reads the image files once and can take a few minutes.
# Reviewed frames without boxes remain part of each split.

# %%
dataset_dir = workspace_path(DATASET_DIR)
dataset_info = describe_dataset(dataset_dir, SOURCE_VERSION)
aligned_print(dataset_info)
if dataset_dir.name != "coco":
    raise ValueError("Set DATASET_DIR to the prepared dataset's coco/ directory")

# %% [markdown]
# ## Prepare a fresh run or resume
#
# Retain the official COCO backbone/detection features and initialize a one-class
# basketball predictor. All parameters are trainable. The exact pretrained hash
# and dataset fingerprint are saved before training and checked again on resume.

# %%
training = yolox.TrainingSettings(
    epochs=2 if SMOKE_RUN else EPOCHS,
    batch_size=BATCH_SIZE,
    train_batch_limit=None,
    image_size=640,
    seed=SEED,
    smoke_run=SMOKE_RUN,
    show_progress=True,
    verbose_output=False,
    resume_run_dir=(workspace_path(RESUME_RUN_DIR) if RESUME_RUN_DIR else None),
)
prepared = producer.prepare_experiment(
    VersionedDataset(dataset_dir.parent),
    model_name="nano",
    class_names=("basketball",),
    logical_dataset="basketball_videos",
    source_notebook="nb03.06.01-yolox_nano-basketball_videos.ipynb",
    env_prefix="YOLOX_VIDEO_NANO",
    settings=producer.ProducerSettings(training, benchmark=False),
    device=DEVICE,
)
inputs = record_training_inputs(prepared, dataset_info)
aligned_print(prepared.summary)
print(f"Pretrained SHA256: {inputs['pretrained_sha256']}")

# %% [markdown]
# ## Train
#
# Save the best checkpoint by validation AP50–95, as in `nb03.03.01`.
# This cell does no held-out test inference or ONNX conversion.

# %%
experiment = producer.evaluation_experiment(prepared)
history = producer.fit_run(
    prepared.run_dir,
    prepared.paths,
    prepared.settings,
    prepared.model,
    experiment,
    prepared.pretrained_path,
    prepared.device,
    WORKSPACE_ROOT,
    original_utc=prepared.original_utc,
    resumed=training.run_mode is yolox.RunMode.RESUME,
)

# %% [markdown]
# ## Review training and continue to export
#
# Copy the printed `RUN_DIR` into `nb03.06.02`. F1, precision, recall, and AP
# on the test split are computed later from ONNX predictions by `nb05.06`.

# %%
history = yolox.read_training_history(prepared.run_dir / "results.csv")
figure, _ = yolox.plot_detection_metrics(history)
display_image(figure, close=True)
best_checkpoint = prepared.run_dir / "weights/best_ckpt.pth"
if not best_checkpoint.is_file():
    raise FileNotFoundError(best_checkpoint)
print(f"RUN_DIR = Path({str(prepared.run_dir)!r})")
print(f"Best checkpoint: {best_checkpoint}")
print("Next: nb03.06.02-yolox_nano-basketball_videos-export.py")
