# Evaluation

Framework-neutral COCO evaluation, versioned prediction artifacts, and cross-model
comparison. This environment must not install Ultralytics, YOLOX, or RF-DETR; producers
in those projects write the shared artifact schema.

## Environment setup

From the workspace root, run `bash scripts/setup_conda_envs.sh "evaluation"`.

## Unit tests

```sh
conda run -p .conda/envs/object-detection-evaluation python -m pytest evaluation/tests
```

Artifacts should be written below `OUTPUT_ROOT/evaluation`, which defaults to
`WORKSPACE_ROOT/outputs/evaluation`.

## Notebooks

Notebook sources use Jupytext's `py:percent` format. From the workspace root, prepare
and run them with:

1. Environment preparation:

```bash
bash scripts/setup_conda_envs.sh evaluation notebook-tools
```

2. Synchronize `.ipynb` with `.py` nobooks:

```bash
make sync-notebooks
```

3. Run a ipynb notebook:

```bash
make run-notebook NOTEBOOK=<notebook file path>
```

Replace the "notebook file path" in the final command as needed.

| Notebook | Purpose | Requirements |
| --- | --- | --- |
| `nb05.01` | Compare YOLO11n, YOLOX Tiny/Nano, and RF-DETR Small/Nano validation and test metrics from published full-run bundles. | Canonical basketball dataset and model evaluation bundles. |
| `nb05.02` | Validate model runtime environment setup. | YOLOX Nano ONNX export. |
| `nb05.03` | Compare four exports on one test image and benchmark CPU and CoreML-first inference. | Canonical basketball dataset and all four ONNX exports. |
| `nb05.04` | Full-video ONNX inference, timing, and annotated previews. | Dribbling WebM and four full-run exports; writes MP4, JSONL, summaries, selection metadata, and comparison CSV. |
| `nb05.05` | Compare PyTorch, ONNX and native Core ML for RF-DETR Small/Nano and YOLOX Nano from recorded exports. | Complete dataset and saved export manifests; no model frameworks or inference. |
| `smoke` | Check evaluation imports and shared workspace paths. | None. |

`nb05.01` includes accuracy and training results when a model's inference benchmark
uses different hardware. Its incompatible timings remain unavailable, with the reason
recorded in the inference report. Displayed timings match the first available benchmark
in model order; the original measurements remain in bundle metadata.

`nb05.04` reads
`DATA_ROOT/sources/downloads/basketball_videos/basketball_dribbling.webm` and
discovers completed full-run exports below `OUTPUT_ROOT/runs/basketball`. It saves
artifacts under `OUTPUT_ROOT/evaluation/video_inference/<execution_id>/`, using
CPU by default with an explicit CoreML-first option. Detection coverage is
descriptive; the clip has no ground-truth frame annotations.

`detection_evaluation.baseline` validates frozen, full-dataset YOLO runs and writes
versioned split artifacts plus metrics. The model packages own their checkpoint loading
and native prediction adapters. The evaluation environment does not import or install
those frameworks.

## Run Protocol And Bundles

`create_run_protocol` captures immutable dataset/model provenance in a run before timed
training. It records the logical dataset and model, source notebook, original UTC,
settings, persisted smoke flag, and compatible canonical/loader dataset identities.
`start_training_attempt` and `finalize_training_attempt` persist synchronized monotonic
attempts; callers provide their framework-specific synchronization callback and may
inject a clock for tests. `capture_training_hardware` records training hardware without
depending on inference benchmarks.

The training attempt owns an exclusive file lock until finalization. A concurrent
trainer is rejected; explicit resume after a hard termination preserves the old attempt
with unknown duration. Once resumed training completes, its bundle is valid but
total/average training time remains unavailable. Recovery never adds an attempt. Model
callers provide completed epoch counts and available GPU/runtime details without
reconstructing elapsed time.

`publish_bundle` stages schema-v1 validation/test prediction artifacts and the training
record below a supplied bundle directory, fsyncs them into an immutable generation, then
atomically switches `manifest.json`. `read_bundle` snapshots one manifest and validates
all referenced SHA256 digests, provenance, schemas, and smoke policy. Pass
`allow_smoke=True` only for explicit smoke inspection; full comparison readers retain
the default rejection.

The setup command selects environment-macos-mps.yml on Apple Silicon and
environment-linux-cuda.yml on Renku Linux. Both profiles use the checkout-local
`.conda/envs/object-detection-evaluation` prefix; on Renku, bootstrap Miniforge first
from the workspace root with bash scripts/install_miniforge_renku.sh.

## Independent export validation stages

`runtime_workflow` defines framework-neutral `ExportPlan`, `ExportSet` and
`RuntimeAdapter` contracts. `runtime_stages` exposes independent export, parity,
full-split accuracy and host timing functions supplied with model-owned callbacks.
New exports use test-only accuracy, five untimed warmups and 100 measured images
once. The shared `runtime_workflow.HOST_TIMING` constant defines the timing budget.
Older manifests retain their original coverage and timing protocol.
No validation stage calls an exporter or retains sessions between calls.

Per-format stage records preserve progress and independent failures. Rerunning
parity or accuracy clears timing while keeping the other report. Timing requires
successful parity and accuracy. `load_export_set` resumes verified schema-1
export evidence after a kernel restart. `require_success` rejects unfinished or
unaccepted validation. Each writer holds the canonical run lock and checks source
immutability, including on failure.

## Saved runtime comparison

[nb05.05](notebooks/nb05.05-basketball_runtime_comparison.py) uses
`detection_evaluation.runtime_comparison.compare_runtime_results`. Empty
`RUN_SELECTIONS` and `EXPORT_SELECTIONS` select each model's latest completed run
and then `<run>/export_validation/model_manifest.json`. A latest run without
validation results stays unavailable; a failed current export remains visible.
The canonical manifest is at
`outputs/exports/basketball/<model>/<run>/model_manifest.json`; the run path is a
relative link to that single report set. Exact export pins derive their source run and
must agree with any run pin. Invalid explicit selections raise without fallback.

The consumer validates provenance, checkpoint, package, prediction and annotation
hashes, then recomputes accuracy for the saved splits using the shared evaluator. It
shows accuracy deltas from each model's checkpoint reference and preserves
failed/incomplete/parity-failed rows as diagnostic. Host latency comparisons require
matching host identity, pixel sequence, warmup/repetition settings and timing
boundaries. Different configurations receive separate timing groups.

CSV, JSON and Markdown reports, including exact selections, are saved below
`outputs/comparisons/basketball_runtime/`; reruns replace the three report files. These are host
measurements and are separate from the frozen mobile protocol and legacy FP32
checkpoint benchmark schema. Existing `nb05.01` bundles remain usable.

## Pretrained versus fine-tuned basketball-video ONNX models

[nb05.06](notebooks/nb05.06-yolox_nano-basketball_videos_comparison.py) evaluates
official COCO-pretrained YOLOX Nano and the Nano fine-tuned on the reviewed CVAT
basketball-video dataset. Follow the
[training/export instructions](../yolox/README.md#basketball-video-fine-tuning-and-onnx-comparison)
to prepare the image dataset and export manifests first.

Configure the same `SOURCE_VERSION` and `DATASET_DIR` as the producer notebooks.
Run with `FINE_TUNED_MANIFEST=None` for baseline-only evaluation, then supply the
fine-tuned manifest and reuse the same `COMPARISON_NAME` for the final report.
Both graphs use 640 × 640 FP32 inputs. Baseline class index 32 (`sports ball`)
and fine-tuned index 0 map to the same dataset basketball category before NMS
and the final detection limit.

Renku Linux defaults to CUDA; the MacBook defaults to `mps`. ONNX Runtime maps
`mps` (or `coreml`) to CoreML CPU/GPU execution, with CPU fallback for unsupported
operators. Set `DEVICE="cpu"` for CPU-only evaluation. An unavailable or failed
CUDA or CoreML provider raises; results record the actual provider list.
Use `MAX_IMAGES=8` for a separate development subset, then `None` for every test
image, including reviewed frames without boxes. Smoke results cannot enter the
full comparison. No model frameworks are imported by this workflow.

Image loading and preprocessing use `NUM_WORKERS=4` CPU threads while inference
processes one image at a time in dataset order. `PREFETCH=4` limits queued or
running preparations ahead of the current image, keeping memory bounded.
Set `NUM_WORKERS=0` for serial loading. These settings control scheduling and
preserve the preprocessing protocol and reuse of verified predictions.

The final notebook section shows paired bounding-box previews from the saved
predictions: blue for COCO-pretrained, orange for fine-tuned, and dashed green
for ground truth. Both models use confidence 0.25. `NUM_EXAMPLES=6` selects
evenly spaced evaluated image IDs; `EXAMPLE_IMAGE_IDS` can select specific frames.
The PNGs are saved below `prediction_examples/` in the comparison output directory.
The section includes box-count tables for all evaluated frames and for each
displayed image: ground truth, predictions, TP, FP, and FN for both models.
Counts use one-to-one, score-ordered matching at confidence 0.25 and IoU 0.50.
The tables are saved alongside the PNGs as `bbox_summary.csv` and `bbox_counts.csv`.

The five metrics are F1, AP50, AP50–95, precision, and recall. Precision/recall/F1
use confidence 0.25 and matching IoU 0.50; AP retains scores from 0.001. Both
models use NMS IoU 0.65 and at most 100 detections per image. Reports include
signed changes in the 0–1 scale and F1 interpretation in percentage points.

Predictions, configuration, per-model metrics, and `comparison.{csv,json,md}`
are saved below
`OUTPUT_ROOT/evaluation/basketball_videos/yolox_nano/<COMPARISON_NAME>/`.
Verified predictions are reused only for identical dataset, graph, image
coverage, settings, and runtime configuration. Choose a new comparison name
after changing inputs. Failed image reads or inference do not publish a
prediction artifact.
