# Frozen-feature label-repair pilot: measured results

Executed on RunPod; 2026-09-24T21:56:00.919088+00:00 to 2026-09-24T21:58:33.098746+00:00. Experiment wall time: 152.2 seconds. Both prespecified seeds completed all three arms, producing 36 predictor/cohort result rows.

A frozen ImageNet-pretrained EfficientNet-B0 encoder supplies features; only new dropout/linear heads are trained. This is a small simulated label-noise/oracle-repair pilot, not the historical full-CNN experiment, a new foundation model or clinical validation.

All training and validation-only temperatures were fixed before test/external evaluation. Each repair arm receives 351 queries and the same continuation budget; the no-repair control receives the same continuation steps. The candidate-excluded cohort reuses the full external predictions, including identical MC draws.

## Calibrated outcomes

Entries are descriptive means across seeds 17 and 29. Full per-seed, calibrated/uncalibrated values, per-class metrics and mechanism receipts are in [results.json](results.json); observed ranges are in [descriptive-summary.json](descriptive-summary.json). Two seeds do not establish superiority or statistical significance.

### test — 1,485 images

| Predictor / repair | Balanced accuracy | Macro F1 | Accuracy | ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| deterministic / no_repair | 0.5330 | 0.3464 | 0.5000 | 0.0615 | 1.4260 | 0.6618 |
| deterministic / random_repair | 0.5378 | 0.3608 | 0.5327 | 0.0602 | 1.3678 | 0.6331 |
| deterministic / bald_repair | 0.5480 | 0.3540 | 0.5131 | 0.0576 | 1.3947 | 0.6504 |
| mc_mean / no_repair | 0.5279 | 0.3401 | 0.4906 | 0.0529 | 1.4483 | 0.6720 |
| mc_mean / random_repair | 0.5275 | 0.3473 | 0.5165 | 0.0535 | 1.3907 | 0.6438 |
| mc_mean / bald_repair | 0.5276 | 0.3417 | 0.4973 | 0.0572 | 1.4163 | 0.6607 |

### external_full — 6,191 images

| Predictor / repair | Balanced accuracy | Macro F1 | Accuracy | ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| deterministic / no_repair | 0.3505 | 0.2640 | 0.3287 | 0.2082 | 2.0043 | 0.8642 |
| deterministic / random_repair | 0.3550 | 0.2740 | 0.3484 | 0.2110 | 2.0027 | 0.8561 |
| deterministic / bald_repair | 0.3538 | 0.2712 | 0.3429 | 0.2092 | 1.9845 | 0.8536 |
| mc_mean / no_repair | 0.3500 | 0.2634 | 0.3264 | 0.2002 | 1.9979 | 0.8614 |
| mc_mean / random_repair | 0.3497 | 0.2718 | 0.3442 | 0.2040 | 1.9963 | 0.8537 |
| mc_mean / bald_repair | 0.3544 | 0.2702 | 0.3386 | 0.2018 | 1.9767 | 0.8508 |

### external_candidate_excluded — 4,736 images

| Predictor / repair | Balanced accuracy | Macro F1 | Accuracy | ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| deterministic / no_repair | 0.3607 | 0.2764 | 0.3428 | 0.1988 | 1.9857 | 0.8539 |
| deterministic / random_repair | 0.3621 | 0.2848 | 0.3602 | 0.2030 | 1.9829 | 0.8460 |
| deterministic / bald_repair | 0.3632 | 0.2832 | 0.3552 | 0.2010 | 1.9582 | 0.8419 |
| mc_mean / no_repair | 0.3556 | 0.2742 | 0.3396 | 0.1915 | 1.9782 | 0.8510 |
| mc_mean / random_repair | 0.3562 | 0.2815 | 0.3548 | 0.1976 | 1.9755 | 0.8435 |
| mc_mean / bald_repair | 0.3627 | 0.2821 | 0.3510 | 0.1938 | 1.9499 | 0.8389 |

## Interpretation

Calibrated MC-mean HAM balanced accuracy is 0.5279 without repair, 0.5275 with random repair and 0.5276 with BALD repair. This pilot does not establish a predictive advantage for BALD. The full external cohorts have balanced accuracy around 0.35 and ECE around 0.20; the measurements do not support clinical deployment. Repairing more simulated corrupt labels is not equivalent to improving held-out predictions.

The pinned image tag names PyTorch 2.4.0, but its actual pre-execution runtime was PyTorch 2.4.1+cu124 / torchvision 0.19.1+cu124. The immutable container digest and actual package versions are retained in the operations receipt and freeze. No laptop real-data pilot ran.

## Oracle accounting

Noise is simulated in the training pool only. A query can return an already-correct label; the matched budget counts every query.

| Seed | Repair arm | Queries | Actually corrupted labels repaired | Random/BALD selection overlap |
|---:|---|---:|---:|---:|
| 17 | no_repair | 0 | 0 | 26 |
| 17 | random_repair | 351 | 72 | 26 |
| 17 | bald_repair | 351 | 81 | 26 |
| 29 | no_repair | 0 | 0 | 19 |
| 29 | random_repair | 351 | 76 | 19 |
| 29 | bald_repair | 351 | 80 | 19 |

## Boundaries

- HAM uses the recovered split: 7,028 training, 1,502 validation and 1,485 test images. No recovered metadata lesion group or exact decoded-pixel group spans those splits; this does not establish patient independence.
- Official ISIC2019 evaluation uses 6,191 mapped images (including the disclosed SCC/AK→akiec coarsening). Excluding 1,455 unresolved radius 4 dHash candidates leaves 4,736. This is a conservative descriptive sensitivity, not an adjudicated independent or 'clean' cohort.
- No image, sample identifier, feature vector, predicted row, private cloud path or checkpoint is included in this public evidence directory. Image/weight licenses are separate from the MIT source license.
- Historical softmax/full-CNN result tables remain unchanged. The new MC path measures head dropout only; its execution does not prove useful uncertainty or clinical safety.

## Reproduction and provenance

The pre-execution [frozen protocol](frozen-protocol.json) records exact source, dataset, split, candidate-list and pretrained-weight hashes, actual environment and settings. The local draft was amended to RunPod before real-data execution. Source/runtime/input setup precedes freeze; publication follows execution. Authorized users must acquire the licensed datasets and pinned weights separately.

Regenerate this report/figure with `python scripts/report_feature_repair_pilot.py ARTIFACT_DIRECTORY`. This command reads aggregate results only and does not train or evaluate a model.

![Calibrated MC-mean results for both fixed seeds](pilot-comparison.png)

## Operations and exact source

There were 3 allocations and 1 real-data experiment. Two setup-only failures were retained: the NumPy API compatibility test failure, then a slow VPS-to-pod transfer. The completed setup passed all90 tests; direct authenticated transfer resolved the transport issue. No model outcome was discarded or rerun.

Combined rate-times-allocation-lifetime estimate: $0.151358. Separately observed account-balance decrease: $0.151470. Itemized provider billing was still pending; neither figure is represented as a settled invoice. All pods were terminated and ephemeral SSH keys removed. See [operations receipt](operations-receipt.json).

[Exact executed-source archive](executed-source.tar.gz) contains only the46 frozen source/config/protocol files, with a [hash manifest](executed-source-manifest.json). The private archive containing medical features, identifiers, predictions and checkpoints is not published.
