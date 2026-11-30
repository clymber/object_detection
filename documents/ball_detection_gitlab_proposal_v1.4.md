# Data-Efficient Ball Detection with DCU GitLab CI/CD

## Proposal for an automated, human-in-the-loop MLOps workflow

**Method:** Error-driven active learning with teacher-assisted annotation  
**Models:** RF-DETR Large (teacher) and YOLOX Nano (student)  
**Infrastructure:** DCU GitLab CI/CD, Slurm/Slinky, Kubernetes, NVIDIA H200 and CVAT

The newly available DCU GitLab GPU computing environment provides an opportunity to move from manually managed experiments to a reproducible, automated model-development workflow. This proposal uses basketball detection as the initial pilot, leveraging the existing `basketball-v0.1` dataset for evaluation, with the intention of extending the workflow to other sports balls as MoveAhead requirements and video data become clearer.

## Proposed pipeline — overview

```mermaid
flowchart TD
    A[Update training dataset] --> B[RF-DETR Large]
    A --> C[YOLOX Nano]
    B --> D[Evaluate and report]
    C --> D
    D --> E{Is YOLOX Nano still improving?}
    E -->|Yes| F[Error-driven sample selection]
    F --> G[RF-DETR pseudo-labelling]
    G --> H[Manual CVAT review]
    H --> A
    E -->|No| I([Final test and report])
```

- **Training:** Both models start from their official pretrained weights in every
  iteration. Iteration 0 skips training; subsequent iterations retrain on the
  cumulative dataset.
- **Sample selection:** Use both models' predictions to identify suspected errors.
- **Human review:** CVAT annotation and verification is the only routine manual
  stage.
- **Automation:** DCU GitLab CI/CD orchestrates the remaining workflow, with Slurm scheduling GPU workloads.
- **Stopping criteria:** Stop when the accuracy target, sustained performance plateau or resource limit is reached (Section 6).

The detailed implementation flow is provided in Section 5.

## 1. Objective

Bootstrap both detectors from official pretrained weights and progressively improve them using a minimal, human-verified training dataset. Prioritise examples that reveal prediction errors instead of indiscriminately expanding the dataset.

The primary objective is to find the smallest evaluated training dataset that enables YOLOX Nano to meet the accuracy requirements for real-time MoveAhead deployment. RF-DETR Large serves as an increasingly capable annotation assistant. Secondary objectives are to reduce manual annotation effort and quantify data and compute efficiency.

A complementary engineering objective is to adopt DCU GitLab CI/CD as the shared orchestration platform for dataset updates, GPU training, evaluation, reporting and annotation-task management. The resulting workflow should be reusable across future ball-detection tasks, rather than requiring a separate manual pipeline for each ball type.

**Initial scope:** basketball detection. Footballs, baseballs and other sports balls are potential future targets, subject to the videos supplied and the team’s requirements. Before extending the target class, agree whether to use a generic `ball` class or separate ball-type classes, and version the annotation guidelines and evaluation datasets accordingly.

## 2. Dataset strategy

| Dataset | Initial source | Initial size | Update policy |
| --- | --- | ---: | --- |
| Training | New basketball frames and relevant negatives from the unlabelled video pool | 0; then 100 seed images | Add 100 verified images per iteration |
| Validation v1.0 | Re-split existing `basketball-v0.1` COCO images | ~3,142 | Frozen within a campaign |
| Test v1.0 | Remaining `basketball-v0.1` COCO images | ~4,712 | Locked; final or predefined milestone evaluation |
| Unlabelled pool | New MoveAhead and other approved videos | TBD | Continuously replenished |

The existing `basketball-v0.1` contains 7,854 images, including 1,166 backgrounds. Reserve the entire dataset for evaluation in the initial basketball experiment. The proposed 40:60 validation/test allocation is provisional; source-level separation and representative coverage take priority over exact counts.

### Versioning and governance

| Version | Evaluation modality | Policy |
| --- | --- | --- |
| v1.0 | Existing COCO images | Initial image benchmark |
| v1.x | COCO images | Controlled annotation corrections or extensions |
| v2.0 | Independently annotated video clips | New video benchmark with temporal metadata |
| v2.x | Annotated videos | Controlled extensions and corrections |

- Version training, validation and test datasets independently; use immutable manifests and checksums.
- Keep related images, source videos and recording sessions in a single partition; check duplicates and near-duplicates against the training pool.
- Verify evaluation annotations, including backgrounds, missed objects and bounding-box quality.
- Use validation for checkpoint selection, threshold tuning and convergence; never use test results to drive acquisition or model selection.
- Retain v1.x as an image regression benchmark after introducing v2.0. Re-evaluate reference models whenever the benchmark version changes.
- Treat target-class changes separately from the image-to-video transition. The initial basketball benchmark cannot establish performance on other ball types; build representative benchmarks for any expanded scope.
- For dense video evaluation, annotate all evaluated frames and preserve video/frame IDs, timestamps and ground truth. Measure processed versus dropped frames separately on the deployment device.

**Limitation:** Resetting model weights removes prior task-specific checkpoint exposure, not historical development exposure or potential overlap with official pretraining data. Audit `basketball-v0.1` provenance and treat v1.x as an initial benchmark, not a guaranteed independent test. Reserve fresh video sessions for the definitive v2.0 test.

## 3. Bootstrap and retraining protocol

| Iteration | Cumulative training images | Operation |
| ---: | ---: | --- |
| 0 | 0 | Load official pretrained models; skip training and evaluate |
| 1 | 100 | Train both models on the seed dataset |
| 2 | 200 | Retrain both models on all verified images |
| 3 | 300 | Retrain both models on all verified images |
| N | 100 × N | Repeat until stopping criteria are met |

At iteration 0, map the official COCO `sports ball` prediction to the basketball target class for both models; ignore other categories. Non-basketball sports-ball predictions count as false positives. Verify the actual checkpoint class mapping before execution. This baseline measures task transfer, not a strictly unseen-class zero-shot setting.

Seed the first 100 images from new video data, preferably across independent clips. Use diversity and error signals from iteration 0, with substantial exploration while predictions remain unreliable.

At every subsequent iteration, independently retrain RF-DETR Large and YOLOX Nano on the entire cumulative dataset, resetting to their respective original official pretrained weights. Do not warm-start from previous task-specific checkpoints. Pin model/checkpoint versions, hashes, training configurations, seeds and the training-budget policy.

## 4. Error-driven sample selection

### 4.1 Acquisition principle

Prioritise suspected false positives (FP), false negatives (FN) and localisation errors. Correct predictions generally have lower acquisition priority, but retain a small exploration component to detect shared blind spots and preserve diversity.

On unlabelled data, true FP/FN status is unknown until human verification. Use disagreement, temporal information and uncertainty as proxies, not as ground truth.

| Error type | What the model needs to learn | Acquisition signal |
| --- | --- | --- |
| False positive | Distinguish target balls from confusing objects/backgrounds | Unmatched detections, inconsistent tracks, hard-negative candidates |
| False negative | Detect missed, small, blurred or occluded target balls | Teacher–student disagreement, temporal gaps, low-confidence candidates |
| Localisation error | Predict accurate bounding boxes | Low IoU between matched detections, inconsistent box geometry |
| Shared blind spot | Recognise scenarios missed by both models | Diverse exploration, temporal tracking gaps, manual discovery |

### 4.2 Teacher–student disagreement

Match detections spatially using an IoU-based association rule. For frames containing multiple objects, apply the analysis to each matched or unmatched detection.

| RF-DETR | YOLOX | Interpretation | Priority |
| --- | --- | --- | --- |
| Detects | Detects | Likely agreement; check box overlap and confidence | Low–medium |
| Detects | Misses | Suspected student FN or teacher FP | High |
| Misses | Detects | Suspected student FP or teacher FN | High |
| Misses | Misses | Possible true negative or shared FN | Investigate via temporal context/exploration |

Neither detector is ground truth. CVAT review establishes the actual errors. Do not assume confidence scores from different architectures are directly comparable without calibration.

### 4.3 Temporal error mining

Use the sequence of frames and object tracks to discover intermittent misses, transient false positives and unstable localisation. For example:

```text
Frame:       t-2      t-1       t       t+1      t+2
RF-DETR:      D        D        -        D        D
YOLOX:        D        D        -        D        D
                                ^
                     Suspected shared false negative
                     High-priority review candidate

D = detection; - = no detection
```

A detection gap is only a candidate error: the ball may be occluded or outside the frame. Track association, motion cues and human review resolve ambiguity. Temporal mining is especially relevant to bouncing balls, motion blur and rapid movement.

### 4.4 Proposed batch allocation

| Acquisition category | Images per batch |
| --- | ---: |
| Suspected false negatives | 30 |
| Suspected false positives | 25 |
| Localisation errors | 15 |
| Other uncertain predictions | 20 |
| Random/diverse exploration | 10 |
| **Total** | **100** |

This is a provisional allocation for established iterations. Increase exploration during bootstrap. Deduplicate overlapping candidate categories, avoid selecting many near-identical consecutive frames, and balance across recording sessions and scenarios. Redistribute unused quotas if there are insufficient candidates.

### 4.5 Annotation workflow

1. Run both current detectors on the remaining unlabelled video pool and retain predictions, confidence, frame IDs and temporal context.
2. Rank candidate frames using disagreement, temporal inconsistencies and uncertainty; apply diversity filtering.
3. Select 100 unique frames. Pre-annotate them using the best validated RF-DETR teacher (official weights at iteration 0 if useful).
4. Create a CVAT task. Humans add missed objects, delete false positives, correct bounding boxes and verify every selected image, including empty/background images.
5. Export verified COCO annotations, validate them, merge into the cumulative dataset and publish the next immutable version. Remove accepted frames from the acquisition pool.

All accepted samples enter training only after human verification. This is teacher-assisted supervised active learning, not knowledge distillation or training on unverified pseudo-labels.

## 5. Automated MLOps workflow

### Adopting the new DCU GitLab GPU environment

DCU’s newly available GitLab environment, integrated with Kubernetes and Slurm/Slinky, provides access to four NVIDIA H200 GPUs according to the infrastructure announcement. This proposal offers a practical pilot for adopting that environment in MoveAhead.

- **Automation:** trigger training and evaluation when a verified dataset version is published.
- **Reproducibility:** track source code, configurations, dataset versions, checkpoints and reports together.
- **Resource efficiency:** schedule GPU workloads through Slurm and run independent training jobs in parallel when resources permit.
- **Team collaboration:** provide a shared pipeline history, job logs and comparative reports for review.
- **Reusability:** extend the same workflow to other ball types without redesigning the orchestration layer.

The following diagram describes the implementation logic.

```mermaid
flowchart TD
    A(["Start: iteration 0, empty training dataset"]) --> B["Load official pretrained weights"]
    B --> C{"Training set empty?"}
    C -->|Yes| D["Skip training"]
    C -->|No| E["Retrain both models on cumulative data"]
    D --> F["Evaluate on fixed validation"]
    E --> F
    F --> G["Generate iteration report"]
    G --> H{"Target reached or stopping rule met?"}
    H -->|Yes| I["Select checkpoint"]
    I --> J["Locked test evaluation"]
    J --> K(["Final report"])
    H -->|No| L["Infer on video pool"]
    L --> M["Error-driven selection"]
    M --> N["Select 100 frames"]
    N --> O["Teacher pseudo-labels"]
    O --> P["Human CVAT review"]
    P --> Q["Publish next dataset"]
    Q --> R["Trigger next iteration"]
    R --> B
```

| Component | Responsibility |
| --- | --- |
| DCU GitLab CI/CD | Orchestrate finite, reproducible iteration pipelines; store reports and manifests |
| Slurm/Slinky + Kubernetes | Schedule GPU workloads on DCU infrastructure |
| RF-DETR Large + YOLOX Nano | Train, evaluate and infer on the acquisition pool |
| CVAT + API/SDK | Annotation task creation, human review, verified export |
| Persistent storage | Versioned datasets, checkpoints and experiment artifacts |

Each dataset publication triggers a new GitLab pipeline. Do not leave a GPU job or CI runner occupied while awaiting human review. Train the two models in parallel when resources permit. A separate annotation-completion workflow publishes the next training manifest and triggers the next iteration.

## 6. Evaluation and stopping criteria

### Metrics and reports

| Metric group | Measurements |
| --- | --- |
| Detection accuracy | Precision, recall, F1, mAP@50, mAP@50:95 |
| Error analysis | FP, FN, localisation errors and scenario-level metrics |
| Data efficiency | F1/mAP versus cumulative training images |
| Annotation efficiency | Review time, added/deleted/corrected boxes, time per accepted image |
| Compute efficiency | GPU hours, training/inference time per iteration |
| Deployment | iPhone/Unity FPS, latency, dropped frames and temporal reliability |

Use identical evaluation settings and document confidence thresholds, IoU matching and averaging conventions. Thresholds may be calibrated on validation, never on test. Store per-iteration metrics, model/checkpoint identifiers, dataset hashes, acquisition decisions and comparative learning curves.

### Stopping policy (provisional)

- **Success:** stop as soon as the student reliably meets the agreed validation accuracy targets (and applicable deployment constraints). Example target: F1 >= 0.90; mAP target TBD.
- **Plateau:** after at least 10 training iterations, stop or review after five successive iterations without a meaningful improvement over the best validation F1 (initial `min_delta = 0.005`).
- **Budget:** stop at 50 training iterations (5,000 images) or if the approved annotation/compute budget is exhausted; review if the unlabelled pool cannot supply a suitable batch.
- Preserve the smallest verified dataset/checkpoint combination satisfying the agreed targets; otherwise retain the best validated student and report that the target was not reached.
- Evaluate the selected checkpoint on the locked test benchmark; report accuracy and device performance separately. Do not feed final test errors back into the same campaign.

Validate borderline results using repeated seeds and, for video benchmarks, uncertainty estimates grouped by recording session. All numerical thresholds above require team approval or empirical calibration.

## 7. Experimental controls

To demonstrate data efficiency rather than simply model improvement, compare error-driven acquisition against a random-sampling control with the same seed dataset, eligible video pool, annotation budget, model initialisation and training/evaluation protocol. Maintain separate acquisition histories and report learning curves across comparable budgets. Where feasible, repeat runs to estimate variability.

Success is measured by the number of verified images and annotation hours needed to reach a target, not only by the final F1. Active learning may reduce the dataset size but cannot guarantee a globally minimal dataset. Optional later work: dataset pruning, followed by retraining and validation, or formal knowledge distillation as a separate experiment.

## 8. Implementation milestones

- [ ] Audit and re-split `basketball-v0.1`; freeze validation/test manifests.
- [ ] Establish a new video pool and annotation guidelines; reserve independent video test sessions.
- [ ] Verify DCU GitLab runner, Slurm submission, H200 access and persistent storage.
- [ ] Implement common evaluator and iteration-0 baseline with official checkpoints.
- [ ] Annotate the 100-image seed; automate independent retraining and reporting.
- [ ] Implement disagreement and temporal error mining, ranking and diversity filtering.
- [ ] Integrate CVAT task creation, human approval and verified dataset export.
- [ ] Implement iteration triggers, checkpoint selection, stopping rules and final evaluation.
- [ ] Compare against random acquisition; introduce annotated video benchmarks v2.0.

## 9. Open decisions and dependencies

| Item | Status |
| --- | --- |
| Validation/test allocation | Proposed 40:60; subject to source grouping and QA |
| Student accuracy and device performance targets | To be agreed |
| Acquisition scoring weights and quotas | Initial proposal; calibrate experimentally |
| Training budget, plateau policy and random seeds | To be finalised |
| CVAT hosting, connectivity and authentication | To be confirmed with DCU |
| GitLab runner, Slurm partitions, storage and quotas | Await actual DCU configuration |
| Video availability, recording diversity and usage rights | To be verified |
| Future ball types and label schema | Confirm with MoveAhead; generic `ball` or separate ball-type classes |

