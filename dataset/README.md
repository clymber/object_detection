# Dataset Builder

COCO/Datumaro preparation and Roboflow downloads. Input data defaults to
`WORKSPACE_ROOT/data`; generated datasets should be placed below
`DATA_ROOT/composed`. Do not store downloaded datasets in this source project.

From the workspace root, run `bash scripts/setup_conda_envs.sh dataset` and
`conda run -p .conda/envs/object-detection-dataset python -m pytest
dataset/tests`. Store the Roboflow API key in the workspace-root
`.roboflow_api_key` file before using Roboflow downloads. This ignored file is
preferred over the `ROBOFLOW_API_KEY` environment variable. The notebooks in
`notebooks/` use the `object-detection-dataset` kernel.

## Versioned datasets

`nb01.07.03-export_datasets.py` composes the reviewed master dataset into
`DATA_ROOT/composed/<target-name>/coco/`. COCO is the canonical detection format;
the matching Ultralytics YOLO export is generated when first requested:

```python
from dataset_builder import Dataset
from dataset_builder.config import DATA_ROOT

dataset = Dataset(DATA_ROOT / "composed" / "football-v0.1")
coco_path = dataset.coco
yolo_path = dataset.yolo
yolo_config = yolo_path / "data.yaml"
```

Both properties return `pathlib.Path` objects. Conversion requires the dataset
environment's Datumaro dependency and prefers hardlinked media, with a byte-copy
fallback. Existing YOLO exports are reused. Keep each version's COCO content
unchanged; compose a new version when its content changes.

The notebook also combines the basketball, football, and Gaelic football COCO
exports into `DATA_ROOT/composed/ball-v0.1/coco/`, with the single class `ball`.
This merge preserves source splits, digest filenames, and background images.

## Reviewed CVAT video releases

Use [nb01.08](notebooks/nb01.08-export_reviewed_cvat_dataset.py) with the
`object-detection-dataset` kernel to export saved annotations from a chosen CVAT
project. Its first cell reloads the export helpers; rerun from that cell after
source changes so an existing kernel uses the current export format.
Interactive runs need no environment variables. Save your usual
settings once in the Git-ignored `dataset/notebooks/.cvat_export.toml`:

```toml
project_id = 2
dataset_name = "basketball_videos"
version = "auto"
video_dir = "data/sources/downloads/basketball_videos"
required_tags = ["reviewed"]
```

The portable notebook has no fixed project; these are local preferences.
`.cvat_export.toml.example` documents all export options. The notebook loads
this file and displays the resolved configuration. With `version="auto"`, it
suggests the next patch version
and displays its destination before exporting; new datasets start at `0.0.1`.
Set an explicit `version` in the TOML file if needed.
Existing versions are never overwritten.

The notebook discovers the selected project's tasks,
original video filenames, and train/val/test subsets, including paginated task
lists. Use `task_ids=[]` for all tasks or an array of task IDs to select some.
Selected tasks must contain unsampled MP4 videos starting at frame zero and
use Train, Validation/Val, or Test subsets in CVAT. `video_dir` in the TOML file
selects their local media directory.
Relative paths resolve from the workspace root, independently of the kernel's
working directory. Versioning, tags, tasks, classes, paths, snapshot reuse,
and FFprobe are all configured in TOML.

The default rule selects frames tagged `reviewed`, including
frames with zero boxes. Additional tags such as `negative` and
`false_negative` are preserved. All `required_tags` must match; optional
`any_tags` and `excluded_tags` arrays provide alternative and exclusion rules.

Store local credentials in the Git-ignored `dataset/notebooks/.cvat_login`:

```ini
[cvat]
url = http://localhost:8080
username = YOUR_CVAT_USERNAME
password = YOUR_CVAT_PASSWORD
```

The placeholder `.cvat_login.example` documents this structure. Keep the login
file private; the notebook does not display or export credentials. Saved native
CVAT image-style XML is cached below `outputs/dataset/cvat_review_exports/`.
Set `snapshot_dir` in `.cvat_export.toml` to a saved snapshot directory to change
selection rules or create another
version without downloading again. Save CVAT edits
before requesting a snapshot; annotation changes during an export are rejected.
Snapshot reuse checks the selected project and, when specified, the exact task
selection, and preserves the saved video identities.

The destination is `data/cvat/exports/<dataset_name>/v<version>/`.
`dataset_name` names a dataset family with one shared media store; keep it fixed
and choose a new `version` for each annotation release. Existing versions
are refused. Use `dataset_name="basketball_videos"` to continue the
basketball dataset. `object_labels=[]` discovers rectangle classes from the
snapshot while excluding frame tags. Set an array to restrict export to classes.
The layout is independent of object classes:

```text
<dataset_name>/
├── README.md
├── UPDATE.md
├── export_coco_dataset.py
├── videos/
│   ├── train/
│   │   └── *.mp4
│   ├── val/
│   │   └── *.mp4
│   └── test/
│       └── *.mp4
└── v<version>/
    ├── annotations/
    │   ├── coco/
    │   │   ├── instances_train.json
    │   │   ├── instances_val.json
    │   │   └── instances_test.json
    │   └── cvat/
    │       └── <split>/
    │           └── <video_id>/
    │               └── annotations.xml
    └── metadata/
        ├── manifest.json
        ├── reviewed_frames.json
        └── splits.json
```

`Validation` in CVAT maps to `val` on disk. Each split has one combined COCO
file, with unique image/annotation IDs and explicit video-to-frame references.
The category list defines the classes; filenames do not encode them. Empty
splits still receive a valid COCO file with the configured categories.
The basketball dataset starts at `v0.0.1`, with the UHD video assigned to Train
and stored under `videos/train/`.

Original MP4s are copied once into the dataset's shared store. Later versions
reuse matching media, checking checksums and refusing changed content. Splits
are versioned: `videos[].split` and `metadata/splits.json` record the current
CVAT assignment. Each split array contains `video_id` and `filepath` records;
`filepath` is relative to the dataset root, such as `videos/train/clip.mp4`.
If a video changes from Test to Train in a later version, its
MP4 stays in its original storage folder and the new manifest references that
same path. Earlier versions keep their original split and annotations.
Source videos may be in `video_dir` directly or its split folders;
already shared media can also be reused when the original source has moved.
Each version contains annotations, a manifest with digests and explicit frame
indices, review metadata, and video-level splits. The dataset root has shared
guidance in `README.md` and version coverage and selection rules in `UPDATE.md`.
Annotation paths are relative to the version folder; `video_path` references
`../videos/<split>/<filename>`. Move or distribute the entire dataset directory
together so those references remain valid. Only configured videos with selected
frames appear; previous versions are not automatically merged. Video IDs always
use `project_<project_id>_task_<task_id>`, derived from CVAT project and task
numbers. Discovery, cached snapshots, COCO records, native XML directories, and
review metadata use this same format. Exports use manifest schema `1.4`, the
custom `coco-video-1.0` annotation format, and shared-media layout `2.0`.

Use the manifest's explicit `selected_frames`, not just its first/last frame
range. Unselected frames in the retained MP4 are not reviewed negatives.
Detection categories come from `object_labels`; frame tags are stored in
`images[].frame_tags` and `metadata/reviewed_frames.json`.
Standard CVAT COCO import does not restore these custom frame tags; use the
native CVAT XML with matching labels/frame mapping or a custom metadata importer.
Tracks are expanded into per-frame boxes by CVAT before filtering, so the
selected XML preserves boxes and tags rather than native track hierarchy.
The custom COCO JSON contains `videos` records with `video_id`, `filepath`,
`width`, and `height`. `filepath` is relative to the dataset root, for example
`videos/train/clip.mp4`. Each `images` record contains `id`, `video_id`,
zero-based `frame_index`, and `frame_tags`, without a fictitious `file_name`.
`annotations[].image_id` links boxes to those records. Bounding boxes use COCO
pixel coordinates `(x, y, width, height)` at the video's original resolution.

Use `VideoDataset` to validate a version and export real COCO images on demand:

```python
from dataset_builder import VideoDataset
from dataset_builder.config import DATA_ROOT

videos = VideoDataset(DATA_ROOT / "cvat/exports/basketball_videos")
print(videos.summary())
coco = videos.export_coco_dataset(
    DATA_ROOT / "composed/basketball_videos/coco",
)
```

Omitting `version` selects the latest available annotation version by numeric
order. Pass `version="0.0.1"` to select a specific release.

The destination must be new. It contains `annotations/instances_<split>.json`
and `images/<split>/<video_id>/frame_<index>.png`. COCO image `file_name` values
are relative to `images/<split>/`, as expected by this project's `Dataset`
class. All listed frames are extracted, including zero-box images. Unlisted
frames are excluded; frame selection uses decoded frame indices, not FPS-based
timestamp estimates. Tags and source media references are retained in
`metadata/video_frames.json` beside the standard image dataset.

Every video archive includes `export_coco_dataset.py`, an identical standalone
copy of the `VideoDataset` implementation. Hand over the entire dataset folder.
Recipients need Python 3.9+ and FFmpeg 5+ and can run:

```bash
python3 /path/to/basketball_videos/export_coco_dataset.py \
  --dst /path/to/new/coco
```

The script defaults to the latest available version; add `--version 0.0.1` to
select a specific release.

Exports use two decoder/encoder threads, one filter thread, and lossless PNG
compression level 1, with frame progress about every five seconds. Pass
`--threads 1` for less CPU load, or `--png-compression 6` for smaller files at
greater CPU cost. Python callers can set `VideoDataset(..., threads=1,
png_compression=1)`. Frame selection groups consecutive indices and searches
the ranges without evaluating every selected index for each decoded frame.

The script locates its dataset beside itself, supports `--ffmpeg` for a custom
executable, and requires no CVAT, workspace installation, or Python packages.
It can also be imported directly: `from export_coco_dataset import VideoDataset`.

Use [nb01.09](notebooks/nb01.09-review_exported_coco_dataset.py) to review the
exported images and boxes in FiftyOne. Set `COCO_DATASET_PATH` to the COCO export
root; sample tags let you browse `train`, `val`, and `test`, including negatives.

FFprobe verifies source video geometry and frame counts. It is discovered from
the kernel environment, PATH, and standard macOS install locations. Set
`ffprobe` in the TOML file to an executable path for a custom install.
For automated runs, explicitly enable the `CVAT_*` environment overrides
with `CVAT_USE_ENVIRONMENT=1`. Enabled overrides take priority over local TOML
preferences, then defaults. Ordinary interactive runs
ignore stale `CVAT_*` variables unless this opt-in flag is enabled.
The notebook never uploads annotations or changes CVAT tags. Annotation import
mode and destination remain separate decisions; Replace removes existing work.

## Animated annotated test video

Create a three-minute 720p H.264 video at 30 FPS from a COCO test split:

```bash
conda run -p .conda/envs/object-detection-dataset \
  python -m dataset_builder.animated_coco_video \
  data/composed/basketball-v0.1/coco/annotations/instances_test.json \
  --output data/processed/ios_benchmark/annotated_test_video_v2/basketball_test.mp4 \
  --ffmpeg .conda/envs/object-detection-evaluation/bin/ffmpeg \
  --ffprobe .conda/envs/object-detection-evaluation/bin/ffprobe
```

Images default to the COCO root's `images/test/`; override with `--images-dir`.
The fixed seed selects 360 distinct images, preserving the positive/background
ratio. Each image moves between randomly selected opposite canvas corners for
0.5 seconds, zooming in or out between 75% and 100% of the largest size that fits.
The full image stays visible. The seed fixes both image selection and motion.
The program streams frames directly to FFmpeg and verifies both completed videos.

Outputs beside the clean MP4 are `_boxes.mp4` for inspecting ground-truth boxes,
`_annotations.json` with final boxes for evaluation, `_generation_manifest.json`
with source details and rendering transforms, and `_README.md` with instructions.
The generation manifest is optional for evaluation. Annotation schema version 2
keeps source IDs, transforms and animation settings out of the evaluation JSON.
The JSON uses COCO-style boxes; its `images` entries identify video frames rather
than image files. Frame indices start at zero; annotation `image_id` equals frame
index + 1. Do not run inference on the boxed preview. Existing output files are
never overwritten.

Use `--duration`, `--seconds-per-image`, `--fps`, `--width`, `--height` and `--seed`
to change the defaults. Durations must produce whole frames and image segments;
the split must contain enough distinct source images. Animated subset F1 is a
separate result from full-test-image F1 and natural-video tracking quality.

## Platform environments

The setup command selects environment-macos-mps.yml on Apple Silicon and
environment-linux-cuda.yml on Renku Linux. Both profiles use the checkout-local
`.conda/envs/object-detection-dataset` prefix; on Renku, bootstrap Miniforge first from the
workspace root with bash scripts/install_miniforge_renku.sh.
