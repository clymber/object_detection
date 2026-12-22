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
# # RF-DETR Small preliminary annotations for CVAT
#
# Generate four prediction-only XML files for the videos already in CVAT
# project 2: Tasks 6, 7, 8, and 9. Boxes are independent on each frame, without
# object tracks. Use the `object-detection-rfdetr` kernel.
# In VS Code, choose Select Kernel > Python Environments and the checkout's
# `.conda/envs/object-detection-rfdetr/bin/python`, then restart the kernel.
#
# This notebook reads CVAT metadata and produces local files. Uploading them is
# a later manual decision. Task 8's existing annotations remain untouched;
# its generated file is available for review alongside the other three.

# %%
from __future__ import annotations

import gc
import os
import sys
from getpass import getpass
from importlib.util import find_spec
from pathlib import Path

if find_spec("rfdetr_pipeline") is None:
    raise ModuleNotFoundError(
        "This notebook requires the object-detection-rfdetr environment.\n"
        f"Current interpreter: {sys.executable}\n"
        "Select the checkout's .conda/envs/object-detection-rfdetr/bin/python "
        "as the notebook kernel, restart it, and run again.\n"
        "If that environment has not been set up, run "
        "'bash scripts/setup_conda_envs.sh rfdetr' from the repository root."
    )

import cv2
import pandas as pd
import torch
from detection_common import Device, configure_stdio_relative_path
from detection_common.utils.json_io import print_json, read_json
from IPython.display import Markdown, display
from PIL import Image

from rfdetr_pipeline.config import DATA_ROOT, OUTPUT_ROOT, WORKSPACE_ROOT
from rfdetr_pipeline.cvat_preannotation import (
    TASK_VIDEOS,
    CvatReader,
    run_preannotation,
    select_small_checkpoint,
    validate_inputs,
)
from rfdetr_pipeline.rfdetr import configure_caches, load_best_model

configure_stdio_relative_path(WORKSPACE_ROOT)
configure_caches(WORKSPACE_ROOT)


def workspace_path(value: str | Path) -> Path:
    """
    Resolve configuration paths independently of the notebook's current directory.
    """
    path = Path(value).expanduser()
    return (path if path.is_absolute() else WORKSPACE_ROOT / path).resolve()


# %% [markdown]
# ## 1. Configure
#
# Defaults process all frames in the four explicitly mapped MP4 videos.
# `CHECKPOINT_PATH=None` selects the latest completed, full-data Small run.
# Start with confidence 0.25; adjust before processing if needed.
#
# For headless runs, set `CVAT_TOKEN`, or `CVAT_USERNAME` and `CVAT_PASSWORD`.
# An interactive session prompts for missing credentials without saving them.
# `CVAT_SNAPSHOT_PATH` can instead point to a saved `cvat_metadata.json` from
# an earlier run, including when running away from the local CVAT server.
# Snapshots are observations; recheck live annotations before a later import.
#
# Set `MAX_FRAMES` to a small positive integer for a smoke run. These XML files
# go into `samples/`, never `annotations/`, and do not cover the complete tasks.
# Environment overrides permit bounded unattended execution without editing
# the notebook source. No CVAT upload is performed in either mode.

# %%
CVAT_BASE_URL = os.environ.get("CVAT_BASE_URL", "http://localhost:8080")
CVAT_PROJECT_ID = 2
CVAT_SNAPSHOT_PATH = os.environ.get("RFDETR_CVAT_SNAPSHOT") or None
VIDEO_DIR = DATA_ROOT / "sources/downloads/basketball_videos"
RUNS_DIR = OUTPUT_ROOT / "runs" / "basketball"
CHECKPOINT_PATH = os.environ.get("RFDETR_CVAT_CHECKPOINT") or None
CONFIDENCE_THRESHOLD = float(os.environ.get("RFDETR_CVAT_THRESHOLD", "0.25"))
DEVICE = os.environ.get("RFDETR_CVAT_DEVICE", "auto")
# MAX_FRAMES = (
#     int(os.environ["RFDETR_CVAT_MAX_FRAMES"])
#     if os.environ.get("RFDETR_CVAT_MAX_FRAMES")
#     else None
# )
MAX_FRAMES = None
CPU_THREADS = 4

display(
    pd.DataFrame(
        [
            {"task_id": task_id, "video": filename, "import_decision": "pending"}
            for task_id, filename in TASK_VIDEOS.items()
        ]
    )
)
if MAX_FRAMES is not None:
    display(Markdown(f"**Smoke samples only: at most {MAX_FRAMES} frames per task.**"))

# %% [markdown]
# ## 2. Read CVAT metadata and validate the source videos
#
# Check source names, project membership, the `basketball` rectangle label,
# dimensions, frame coverage, and existing annotation counts. This first
# workflow requires frame zero, step one, and no deleted frames. It rejects
# unexpected sampling instead of guessing a mapping.
#
# Existing annotations do not prevent prediction generation. The table records
# which imports would replace current work; Task 8's decision remains pending.

# %%
reader = None
if CVAT_SNAPSHOT_PATH is not None:
    snapshot = read_json(workspace_path(CVAT_SNAPSHOT_PATH))
else:
    token = os.environ.get("CVAT_TOKEN")
    if token:
        reader = CvatReader(CVAT_BASE_URL, token)
        del token
    else:
        username = os.environ.get("CVAT_USERNAME") or input("CVAT username: ")
        password = os.environ.get("CVAT_PASSWORD") or getpass("CVAT password: ")
        reader = CvatReader.login(CVAT_BASE_URL, username, password)
        del password
    snapshot = reader.snapshot(CVAT_PROJECT_ID, TASK_VIDEOS)
if snapshot["project_id"] != CVAT_PROJECT_ID:
    raise ValueError("The snapshot belongs to a different CVAT project")
video_info = validate_inputs(snapshot, VIDEO_DIR, TASK_VIDEOS)
display(
    pd.DataFrame(
        [
            {
                "task_id": task["id"],
                "video": task["source_name"],
                "frames": task["size"],
                **task["annotation_counts"],
                "metadata_observed": snapshot["observed_at"],
            }
            for task in snapshot["tasks"]
        ]
    )
)

# %% [markdown]
# ## 3. Compare local frames with CVAT
#
# With a live connection, display paired local/CVAT frames at zero and 121
# (or the final frame of a shorter clip). The compressed CVAT image can differ
# slightly in pixels; check that the scene and frame position agree. These
# checks do not measure detection accuracy. An offline snapshot cannot provide
# a new live frame comparison.

# %%
if reader is None:
    display(Markdown("Using a saved snapshot; live CVAT frame comparison skipped."))
else:
    for task in snapshot["tasks"]:
        capture = cv2.VideoCapture(str(VIDEO_DIR / task["source_name"]))
        indices = {0, min(121, task["size"] - 1)}
        try:
            for frame_index in range(max(indices) + 1):
                readable, frame = capture.read()
                if not readable:
                    raise ValueError(f"Cannot decode alignment frame {frame_index}")
                if frame_index not in indices:
                    continue
                local = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                server = reader.frame(task["id"], frame_index)
                pair = Image.new("RGB", (960, 270))
                for column, image in enumerate((local, server)):
                    image.thumbnail((480, 270))
                    pair.paste(image, (column * 480, 0))
                display(
                    Markdown(f"Task {task['id']}, frame {frame_index}: local / CVAT")
                )
                display(pair)
        finally:
            capture.release()

# %% [markdown]
# ## 4. Select the checkpoint and load the model once
#
# The loader restores the trained resolution and selected EMA/regular weights.
# It leaves training metadata unchanged. Model category IDs are read from the
# saved mapping; CVAT boxes reference the existing label by name.
#
# `DEVICE="auto"` prefers CUDA, then MPS, then CPU. A small prediction checks
# the selected device before the long run. If an automatic MPS prediction is
# unsupported, reload on CPU and report that choice. An explicitly selected
# device failure is raised. Devices are never changed halfway through a video.

# %%
selection = select_small_checkpoint(
    RUNS_DIR,
    None if CHECKPOINT_PATH is None else workspace_path(CHECKPOINT_PATH),
)
print_json(selection, title="Checkpoint selection:")
device = Device.auto_choose().value if DEVICE == "auto" else DEVICE
torch.set_num_threads(CPU_THREADS)
model, checkpoint_metadata = load_best_model(
    selection["run_dir"], device=device, write_metadata=False
)
first_task = snapshot["tasks"][0]
capture = cv2.VideoCapture(str(VIDEO_DIR / first_task["source_name"]))
try:
    readable, smoke_frame = capture.read()
    if not readable:
        raise ValueError("Could not read the device smoke frame")
finally:
    capture.release()
try:
    with torch.inference_mode():
        model.predict(
            smoke_frame[:, :, ::-1],
            threshold=CONFIDENCE_THRESHOLD,
            include_source_image=False,
        )
except (RuntimeError, NotImplementedError) as error:
    if DEVICE != "auto" or device != "mps":
        raise
    print(f"MPS smoke prediction failed; selecting CPU before processing: {error}")
    del model
    gc.collect()
    torch.mps.empty_cache()
    device = "cpu"
    model, checkpoint_metadata = load_best_model(
        selection["run_dir"], device=device, write_metadata=False
    )
    with torch.inference_mode():
        model.predict(
            smoke_frame[:, :, ::-1],
            threshold=CONFIDENCE_THRESHOLD,
            include_source_image=False,
        )
print_json({"device": device, **checkpoint_metadata}, title="Loaded checkpoint:")

# %% [markdown]
# ## 5. Generate four local annotation files
#
# Each frame has independent boxes, including multiple basketballs where found.
# Empty-prediction frames remain in the XML and JSONL. XML boxes are clipped to
# source image bounds; raw model geometry and confidence stay in the JSONL.
# Occlusion is left at its default for manual correction. No annotated MP4 is
# encoded. Processing time includes decoding, prediction, previews, and writes.
#
# Every execution creates a new output directory. A task's final XML appears
# only after its expected coverage and geometry pass validation. Failed runs
# retain logs and a failure manifest. Keep partial/sample files out of full-task
# uploads. The model remains loaded across all four videos.

# %%
execution_dir = run_preannotation(
    model,
    snapshot,
    VIDEO_DIR,
    checkpoint_metadata,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    category_id=selection["category_id"],
    output_root=OUTPUT_ROOT,
    max_frames=MAX_FRAMES,
)
print(f"Execution directory: {execution_dir}")

# %% [markdown]
# ## 6. Inspect artifacts and predictions
#
# The saved manifest distinguishes successful XML generation from the pending
# import decision. Previews and counts are diagnostic, not an accuracy score.
# Review missed balls and empty-prediction frames as well as detected objects.

# %%
manifest = read_json(execution_dir / "manifest.json")
display(
    pd.DataFrame(
        [
            {
                key: result.get(key)
                for key in (
                    "task_id",
                    "generation_status",
                    "processed_frames",
                    "boxes",
                    "frames_without_predictions",
                    "duration_s",
                    "would_replace_existing",
                    "import_decision",
                )
            }
            for result in manifest["tasks"]
        ]
    )
)
for result in manifest["tasks"]:
    xml = execution_dir / result["xml_path"]
    href = os.path.relpath(xml, WORKSPACE_ROOT / "rfdetr/notebooks")
    display(
        Markdown(
            f"Task {result['task_id']}: [{xml.name}]({href}) | "
            f"[CVAT task]({result['task_url']}) | import decision pending"
        )
    )
    for preview_path in result["previews"]:
        with Image.open(execution_dir / preview_path) as preview:
            display(preview.copy())

# %% [markdown]
# ## 7. Upload only after reviewing the files
#
# Use each existing task's **Actions > Upload annotations > CVAT 1.1** menu,
# matching its XML filename to Task 6, 7, 8, or 9. Project-level Import dataset
# creates new tasks. Each XML covers all frames in its video, across all jobs.
# If this was a smoke run, its samples do not cover the complete tasks.
#
# An upload replaces the selected task's existing annotations. Save open edits,
# inspect current annotations, and export any manual work before choosing a
# replacement. **Task 8's prediction-only file is for review; its import remains
# your decision.** This notebook does not merge or change its manual tracks.
# Check first/middle/last, empty, and job-boundary frames after any chosen import.
#
# Correct loose boxes, missed balls, occlusion, and motion blur. Decide whether
# illustrated basketballs/posters are targets. Reviewed final CVAT/COCO exports
# belong in a later `data/cvat/exports/basketball_videos/v<version>/` release;
# these local drafts do not overwrite `v0.1.0`.
#
# ## 8. Regenerate XML without rerunning inference
#
# After restarting the kernel, import `regenerate_annotations` and use:
#
# ```python
# from rfdetr_pipeline.cvat_preannotation import regenerate_annotations
#
# regenerated_dir = regenerate_annotations(
#     workspace_path("outputs/rfdetr/cvat_preannotation/<execution_id>"),
#     confidence_threshold=0.35,
# )
# ```
#
# This creates new XML files from complete saved logs. The threshold must be
# at least the original inference threshold; lowering it requires new model
# predictions. Sample executions remain labeled as samples after regeneration.
