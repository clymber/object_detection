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
# # Review an exported COCO dataset in FiftyOne
#
# Run with the `object-detection-dataset` kernel. Set `COCO_DATASET_PATH` to the
# exported image dataset root containing `annotations/instances_<split>.json`
# and `images/<split>/`. Review boxes and images without boxes in the FiftyOne UI.

# %%
from pathlib import Path

import fiftyone as fo
from detection_common import configure_stdio_relative_path

from dataset_builder.config import DATA_ROOT, WORKSPACE_ROOT

configure_stdio_relative_path(WORKSPACE_ROOT)

# %% [markdown]
# ## Choose the COCO dataset
#
# Change this path to your export. Relative paths resolve from the workspace root.

# %%
# COCO_DATASET_PATH = DATA_ROOT / "composed" / "basketball_videos" / "coco"
COCO_DATASET_PATH = DATA_ROOT / "cvat" / "exports" / "test_export_coco"
coco_path = Path(COCO_DATASET_PATH).expanduser()
if not coco_path.is_absolute():
    coco_path = WORKSPACE_ROOT / coco_path
coco_path = coco_path.resolve()
if not (coco_path / "annotations").is_dir():
    raise FileNotFoundError(f"COCO annotations directory not found: {coco_path}")
print(f"Reviewing: {coco_path}")

# %% [markdown]
# ## Import images and boxes
#
# Each available split becomes a sample tag: `train`, `val`, or `test`.
# Images without boxes are included. Each run creates a temporary FiftyOne dataset.

# %%
dataset = fo.Dataset()
for split in ("train", "val", "test"):
    labels_path = coco_path / "annotations" / f"instances_{split}.json"
    if not labels_path.is_file():
        continue
    dataset.add_dir(
        dataset_type=fo.types.COCODetectionDataset,
        data_path=(coco_path / "images" / split).as_posix(),
        labels_path=labels_path.as_posix(),
        label_types=["detections"],
        label_field="ground_truth",
        tags=[split],
    )

if not len(dataset):
    raise ValueError("No images imported; check COCO_DATASET_PATH and its split files.")
print(dataset)
print("Images by split:", dataset.count_sample_tags())

# %% [markdown]
# ## Open FiftyOne
#
# Enable `ground_truth` to see boxes. Use the sample tags to filter by split,
# and open an image to inspect it at full size. Edits in FiftyOne are not written
# back to the source COCO files.

# %%
session = fo.launch_app(dataset)
session.show()

# %%
session.freeze()
