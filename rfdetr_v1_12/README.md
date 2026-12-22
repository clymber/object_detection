# RF-DETR v1.12.x Pipeline

Independent sibling of [`../rfdetr`](../rfdetr/README.md), retaining the same
`src/`, `tests/`, `scripts/`, `notebooks/`, platform manifests, and editor setup.
The installed package is `rfdetr-v1-12-pipeline`; imports use
`rfdetr_v1_12_pipeline`. The original RF-DETR 1.11 project remains available.
Dataset preparation belongs to `dataset-builder`; metrics and portable artifact
schemas belong to `detection-evaluation`.

## Setup and patch updates

Run from the workspace root:

```bash
bash scripts/setup_conda_envs.sh rfdetr_v1_12
conda run -p .conda/envs/object-detection-rfdetr_v1_12 \
  python -m pytest rfdetr_v1_12/tests
```

Use the `object-detection-rfdetr_v1_12` notebook kernel. Setup selects
`environment-macos-mps.yml` on Apple Silicon and `environment-linux-cuda.yml`
on Renku. The Linux profile uses CUDA 13.0 PyTorch wheels and headless OpenCV.

All RF-DETR dependency declarations allow `>=1.12,<1.13`, including the training,
ONNX, and macOS Core ML extras. Runtime checks accept the same stable release
series and record the installed version in run and prediction metadata.
To install the newest available 1.12 patch without editing a pin:

```bash
conda env update -p .conda/envs/object-detection-rfdetr_v1_12 \
  -f rfdetr_v1_12/environment-macos-mps.yml
```

On Renku, use `environment-linux-cuda.yml` instead. Re-run the setup command
afterward if workspace packages or kernel registration need refreshing; its
manifest cache alone does not check for newly published dependency versions.

## Basketball notebooks

| Workflow | Training and evaluation | Export and runtime validation | Input |
| --- | --- | --- | --- |
| Nano | [nb06.01.01](notebooks/nb06.01.01-rfdetr_nano-basketball.py) | [nb06.01.02](notebooks/nb06.01.02-rfdetr_nano-basketball-export.py) | 640 × 640 |
| Large | [nb06.02.01](notebooks/nb06.02.01-rfdetr_large-basketball.py) | [nb06.02.02](notebooks/nb06.02.02-rfdetr_large-basketball-export.py) | 704 × 704 |

`nb06.01.*` migrates the original `nb04.04.*` Nano workflow. Both experiments
use `DATA_ROOT/composed/basketball-v0.1.1`, which defaults to
`/Users/clymber/studio/object_detection/data/composed/basketball-v0.1.1`
in this checkout. Absolute `OBJECT_DETECTION_DATA_ROOT` and
`OBJECT_DETECTION_OUTPUT_ROOT` overrides support Renku and mounted data.
Neither notebook depends on its launch directory.

Large uses the current `RFDETRLarge` constructor with `rf-detr-large-2026.pth`
pretrained weights and its native 704 × 704 input. It does not use the deprecated
Large architecture. See the upstream [model configuration][config] and
[1.12 migration guide][migration]. Nano retains 640 × 640 from `nb04.04`.
Accuracy and timing comparisons must account for these different input sizes.

Training runs for up to 100 epochs with validation-only checkpoint selection,
then reports held-out test metrics, training history, and prediction grids.
Full training requires an allocated Renku CUDA GPU. Large may need a smaller
batch size or gradient checkpointing if GPU memory is limited.

```bash
make sync-notebooks
RFDETR_SMOKE=1 make run-notebook \
  NOTEBOOK=rfdetr_v1_12/notebooks/nb06.01.01-rfdetr_nano-basketball.ipynb
RFDETR_SMOKE=1 make run-notebook \
  NOTEBOOK=rfdetr_v1_12/notebooks/nb06.02.01-rfdetr_large-basketball.ipynb
```

Set `RFDETR_SMOKE=0` for full training. Notebook overrides pin the model variant
and Large resolution; other `RFDETR_*` environment controls match the original
pipeline. Resume with `RFDETR_MODE=resume` and `RFDETR_RUN_DIR=<exact run>`.
The saved model, dataset identity, and resolution must match.

## Artifacts and local checks

Runs live under `OUTPUT_ROOT/runs/basketball/rfdetr_v1_12/`; the export notebooks
search this directory by default. Run names retain `rfdetr_nano` or
`rfdetr_large` for the shared schema. This keeps Nano run discovery separate
from the original 1.11 experiments. Reusable weights/caches remain under
`models/`, and derived loader layouts under `DATA_ROOT/processed/rfdetr/`.

Export notebooks reload each run's saved resolution and class mapping and offer
independent ONNX/Core ML conversion, parity, full-test accuracy, host timing,
and saved prediction grids. macOS supports CPU/MPS checkpoint inference;
ONNX uses CPU and Core ML uses its configured compute policy. Reports live
under `outputs/exports/`, models under `models/exports/`, with links from the run.

Regenerate reports from a completed run without training:

```bash
conda run -p .conda/envs/object-detection-rfdetr_v1_12 python -m \
  rfdetr_v1_12_pipeline.postprocess_cli --run-dir <run>
```

Check both architectures on synthetic images without downloading weights:

```bash
conda run -p .conda/envs/object-detection-rfdetr_v1_12 \
  python rfdetr_v1_12/scripts/check_runtime.py --device cpu
```

Use `--device mps` for Apple GPU inference or `--device cuda` on Renku.
Linux setup runs the CUDA check automatically; also run the two-epoch notebook
smokes there before full training. Local CPU/MPS checks do not validate CUDA
training or real-checkpoint exports.

[config]: https://github.com/roboflow/rf-detr/blob/1.12.1/src/rfdetr/config.py
[migration]: https://github.com/roboflow/rf-detr/blob/1.12.1/docs/getting-started/migration.md
