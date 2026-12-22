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
# # Export reviewed CVAT frames as a versioned video dataset
#
# Choose a CVAT project, read its saved annotations and frame tags, and export
# corrected boxes selected by tag, including reviewed frames with no boxes.
# Run with the `object-detection-dataset` kernel. This notebook supports MP4 video
# tasks with unsampled frames starting at zero and axis-aligned rectangle boxes.
#
# Releases go below `data/cvat/exports/<dataset_name>/v<version>/`, sharing videos
# in the dataset's `videos/` directory. Existing versions are never overwritten.
# Configure the export in `.cvat_export.toml`. This notebook
# requests annotation exports; it does not change CVAT boxes, tracks, or tags.
# Run from the first cell after helper changes; it refreshes cached imports in
# an existing kernel before loading settings or creating a release.

# %%
from __future__ import annotations

import importlib
import os

import pandas as pd
from detection_common import configure_stdio_relative_path
from detection_common.utils.json_io import print_json, read_json
from IPython.display import Markdown, display

import dataset_builder.cvat_export_settings as export_settings
import dataset_builder.cvat_review_export as review_export
import dataset_builder.cvat_video_layout as video_layout
import dataset_builder.video_dataset as video_dataset
from dataset_builder.config import SUBPROJECT_ROOT, WORKSPACE_ROOT

# Reload dependencies before their consumers so an existing kernel uses the
# on-disk split schema, shared documentation layout, and standalone exporter.
for helper in (video_layout, video_dataset, review_export, export_settings):
    importlib.reload(helper)

from dataset_builder.cvat_export_settings import load_export_settings
from dataset_builder.cvat_review_export import (
    CvatExportClient,
    export_reviewed_dataset,
    read_login,
    selection_summary,
    snapshot_detection_labels,
    snapshot_sources,
)

configure_stdio_relative_path(WORKSPACE_ROOT)


# %% [markdown]
# ## 1. Load export settings
#
# Edit `.cvat_export.toml` beside this notebook. Its `.example` file documents
# project selection, versioning, tag rules, tasks, classes, paths, and tool options.
# Credentials come from `.cvat_login`. Check the resolved settings below before
# exporting. No notebook settings edits or environment variables are required.

# %%
config = load_export_settings()
print_json(config.summary())

# %% [markdown]
# ## 2. Download a saved annotation snapshot
#
# Save open CVAT edits before exporting. `.cvat_login.example` documents the
# private login file; credentials stay in memory. If a task changes during
# its export, the helper requires a fresh snapshot.
#
# CVAT for images 1.1 preserves tags and expands tracks into per-frame boxes
# before selection. Source XML snapshots stay below `outputs/`. To change the
# filter without downloading again, set `snapshot_dir` in `.cvat_export.toml`.
# Reuse checks the project and task selection. Video IDs always use
# `project_<project_id>_task_<task_id>`, including for cached annotations.

# %%
if config.snapshot_dir is None:
    client = CvatExportClient(read_login(config.login_file))
    sources = client.discover_sources(config.project_id, task_ids=config.task_ids)
    display(pd.DataFrame([source.__dict__ for source in sources]))
    snapshot_dir = client.download_snapshot(
        config.cache_root, sources, project_id=config.project_id
    )
else:
    snapshot_dir = config.snapshot_dir
sources = snapshot_sources(
    snapshot_dir, project_id=config.project_id, task_ids=config.task_ids
)
object_labels = config.object_labels or snapshot_detection_labels(snapshot_dir)
if not object_labels:
    raise ValueError("No detection labels found; configure rectangle labels in CVAT.")
print(f"Source snapshot: {snapshot_dir}")
display(pd.DataFrame([source.__dict__ for source in sources]))
print_json({"object_labels": object_labels})

# %% [markdown]
# ## 3. Inspect which frames match
#
# A reviewed frame may contain zero boxes. Selection is based on tags, not
# detection count. The source tag names are preserved exactly as saved in CVAT.
# `reviewed` means the entire frame has been checked, including missed objects.

# %%
summary = selection_summary(snapshot_dir, config.rule)
display(pd.DataFrame(summary))
selected_count = sum(row["selected_frames"] for row in summary)
print(f"Selected frames: {selected_count:,}")
if not selected_count:
    raise ValueError("No frames match this rule; no dataset version will be created.")

# %% [markdown]
# ## 4. Create the immutable dataset version
#
# Run this cell after inspecting the selection above. The helper verifies local
# video dimensions, frame counts, and checksums. Each original MP4 is copied once
# to `<dataset_name>/videos/<split>/` and reused by later annotation versions,
# without extracting or renumbering frames. Changed media content is refused.
# Each version uses the current CVAT splits; an existing video may remain stored
# under its earlier split's folder. Its manifest records the actual media path
# and the version's split separately. An existing annotation version is refused.
# FFprobe is discovered from the kernel environment, PATH, or standard macOS
# install locations. Set `ffprobe` in `.cvat_export.toml` for a custom executable.
#
# The dataset has shared media plus separate annotation versions:
#
# - `<dataset_name>/README.md`: shared dataset guide.
# - `<dataset_name>/UPDATE.md`: version coverage and selection rules.
# - `<dataset_name>/export_coco_dataset.py`: standalone COCO image exporter.
# - `<dataset_name>/videos/{train,val,test}/`: original clips stored once.
# - `v<version>/annotations/cvat/<split>/<video_id>/annotations.xml`: boxes/tags.
# - `v<version>/annotations/coco/instances_{train,val,test}.json`: split COCO files.
# - `v<version>/metadata/manifest.json`: source identities, digests, frame indices.
# - `v<version>/metadata/reviewed_frames.json`: selected frame tags and attributes.
# - `v<version>/metadata/splits.json`: split records with `video_id` and `filepath`.
#
# Both guides live in the dataset root; version details appear in `UPDATE.md`.
# Split `filepath` values are relative to the dataset root, such as
# `videos/train/clip.mp4`, and record the actual storage path even after a split
# change. Manifest annotation paths are relative to `v<version>/`; `video_path`
# uses `../videos/...`. Move the entire dataset directory together when sharing it.
#
# `Validation` in CVAT maps to `val` on disk. COCO JSON uses `coco-video-1.0`:
# `videos` records provide actual dataset-root-relative MP4 paths and dimensions.
# `images` records link `video_id` and zero-based `frame_index`, retaining tags.
# No nonexistent image filenames are emitted. The packaged script extracts all
# listed frames into a standard COCO image dataset when requested:
#
# ```bash
# python3 export_coco_dataset.py --dst /path/to/new/coco
# ```
#
# Omitting `--version` selects the latest available version by numeric order.
# Add `--version 0.0.1` to choose a specific release.
# The exporter limits CPU threading and uses light lossless PNG compression.
# Add `--threads 1` for less CPU load; frame progress appears while extracting.
#
# It needs Python and FFmpeg, without CVAT or this repository. Native CVAT XML
# retains the selected boxes and tags for re-import. Existing tracks are expanded
# into independent frame-level boxes; source exports remain in the snapshot.

# %%
release_dir = export_reviewed_dataset(
    snapshot_dir,
    config.video_dir,
    config.exports_root,
    config.version,
    dataset_name=config.dataset_name,
    rule=config.rule,
    object_labels=object_labels,
    ffprobe=config.ffprobe,
)
print(f"Released dataset: {release_dir}")

# %% [markdown]
# ## 5. Inspect the result
#
# Only indices explicitly listed in `selected_frames` are annotated. Frames
# between the first and last selected indices must not be treated as reviewed
# negatives. Keep `negative` tags in the review metadata; detection categories
# contain only the resolved object labels. Re-importing selected XML with Replace
# removes other existing task annotations, so decide on the import destination
# and mode separately. This notebook never uploads annotations.

# %%
manifest = read_json(release_dir / "metadata/manifest.json")
review = read_json(release_dir / manifest["review_metadata"])
rows = []
for video in manifest["videos"]:
    coco = read_json(release_dir / video["annotations"]["coco"])
    images = [
        image for image in coco["images"] if image["video_id"] == video["video_id"]
    ]
    image_ids = {image["id"] for image in images}
    annotations = [
        annotation
        for annotation in coco["annotations"]
        if annotation["image_id"] in image_ids
    ]
    positive_ids = {annotation["image_id"] for annotation in annotations}
    rows.append(
        {
            "video_id": video["video_id"],
            "task_id": video["cvat_task_id"],
            "split": video["split"],
            "selected_frames": len(images),
            "boxes": len(annotations),
            "frames_without_boxes": sum(
                image["id"] not in positive_ids for image in images
            ),
        }
    )
    for kind, relative in video["annotations"].items():
        href = os.path.relpath(release_dir / relative, SUBPROJECT_ROOT / "notebooks")
        display(Markdown(f"{video['video_id']}: [{kind.upper()} annotations]({href})"))
display(pd.DataFrame(rows))
print(f"Review records: {len(review['frames']):,}")
