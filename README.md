# TrustQueryNet — I built a label-repair pipeline, then built the controls that could kill it

Skin-lesion classification (HAM10000) under injected label noise. The question is not
"does repairing labels help" but **"does it still help once you compare it against a
matched-budget random-repair control and a clean-label upper bound"**. It mostly does not,
and the numbers below say so.

[![CI](https://github.com/stelioszach03/TrustQueryNet/actions/workflows/ci.yml/badge.svg)](https://github.com/stelioszach03/TrustQueryNet/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ConvNeXt--Tiny-EE4C2C?style=flat-square)](https://pytorch.org/)

Solo research project by Stelios Zacharioudakis.
**Manuscript only — not published, not peer-reviewed, not submitted.**

![Internal vs external summary: all three arms are indistinguishable, and all three lose ~27 accuracy points and gain ~0.16 ECE under domain shift](paper/paper_figures/internal_external_summary.png)

*Blue = HAM10000 test, orange = ISIC 2019. The three arms are indistinguishable; the
internal→external gap is not.*

---

## Results

Locked `e12` ConvNeXt-Tiny recipe, calibrated (temperature-scaled) test metrics, mean ± std.
Every row links to the committed aggregate table; every aggregate has a per-seed CSV and the
resolved config that produced it next to it.

### Internal — HAM10000 test set, 5 seeds (42, 52, 62, 72, 82)

| Arm | Accuracy | Macro-F1 | ECE | Macro-AUROC | AURC |
|---|---:|---:|---:|---:|---:|
| Trusted repair | **0.8350 ± 0.0059** | 0.7152 ± 0.0216 | 0.0445 ± 0.0090 | 0.9382 ± 0.0133 | 0.0728 ± 0.0186 |
| No repair | 0.8321 ± 0.0071 | 0.7145 ± 0.0130 | **0.0356 ± 0.0075** | 0.9460 ± 0.0128 | 0.0622 ± 0.0093 |
| Random repair (matched budget) | 0.8319 ± 0.0051 | 0.7105 ± 0.0239 | 0.0356 ± 0.0071 | **0.9521 ± 0.0128** | **0.0588 ± 0.0145** |

Evidence: [`artifacts/paper_tables/internal_main/ablation_table.json`](artifacts/paper_tables/internal_main/ablation_table.json)

**Repair buys +0.3 accuracy points over doing nothing, and loses to spending the same budget
at random on both AUROC and AURC.** Selective prediction — the thing this pipeline exists for
— is where random repair wins.

The paired seed-level comparison says the same thing more precisely
([`artifacts/paper_tables/significance/paired_significance.md`](artifacts/paper_tables/significance/paired_significance.md)):

| Comparison | Metric | Δ | 95 % paired bootstrap CI |
|---|---|---:|---|
| Repair − no repair | calibrated macro-F1 | +0.0007 | [−0.0231, +0.0217] |
| Repair − random repair | calibrated macro-F1 | +0.0046 | [−0.0112, +0.0262] |
| Repair − no repair | calibrated accuracy | +0.0030 | [−0.0065, +0.0131] |

Every interval crosses zero. With 5 seeds the exact sign-flip p-value cannot go below 0.0625,
so these are effect sizes with uncertainty, not a significance test.

### Anchors — how much headroom is there at all

| Arm | Seeds | Accuracy | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| Clean-label upper bound | 3 | 0.8521 ± 0.0055 | 0.7330 ± 0.0288 | 0.0389 ± 0.0176 |
| Generalized cross-entropy, no repair | 3 | 0.6774 ± 0.0012 | **0.1224 ± 0.0122** | 0.0268 ± 0.0381 |

Evidence: [`artifacts/paper_tables/noisy_anchor/ablation_table.json`](artifacts/paper_tables/noisy_anchor/ablation_table.json)

The clean upper bound is 1.7 points above trusted repair, so there was ~1.7 points of headroom
and repair captured 0.3 of it. GCE — a standard noise-robust loss — **collapses** in this
regime: macro-F1 0.12 means it is predicting the majority class and little else.

### External — official ISIC 2019 test set, 5 seeds

| Arm | Accuracy | Macro-F1 | ECE | Macro-AUROC | AURC |
|---|---:|---:|---:|---:|---:|
| Trusted repair | 0.5692 ± 0.0145 | 0.4427 ± 0.0117 | 0.2000 ± 0.0253 | 0.8125 ± 0.0180 | 0.2804 ± 0.0299 |
| No repair | 0.5630 ± 0.0078 | 0.4288 ± 0.0123 | 0.2016 ± 0.0123 | 0.8168 ± 0.0154 | 0.2749 ± 0.0183 |
| Random repair | 0.5591 ± 0.0203 | 0.4311 ± 0.0328 | 0.2149 ± 0.0395 | 0.8114 ± 0.0337 | 0.2905 ± 0.0669 |

Evidence: [`artifacts/paper_tables/external_main/ablation_table.json`](artifacts/paper_tables/external_main/ablation_table.json)

**This is the result worth remembering.** Under domain shift, accuracy falls
**0.835 → 0.569** and calibration error rises **0.0445 → 0.2000** — a 4.5× blow-up, *after*
temperature scaling on in-distribution validation data. Whatever the repair strategy, a model
that looks well-calibrated on HAM10000 is badly overconfident on ISIC 2019. The choice among
the three arms is irrelevant next to that.

### Overlap audit

10,015 HAM10000 samples vs 6,191 ISIC 2019 external samples: **0 exact duplicates**, but
**14,185 near-duplicate candidate pairs** at dHash threshold 4, which were *not* manually
adjudicated. Evidence:
[`artifacts/overlap/ham10000-isic2019/overlap_report.json`](artifacts/overlap/ham10000-isic2019/overlap_report.json).

## Experimental setup

| | |
|---|---|
| Backbone | ConvNeXt-Tiny via `timm`, 224 px, AMP |
| Noise | transition-matrix, rate 0.2 → **realized flip rate 0.039–0.048** per seed |
| Split | lesion-level / group-aware, persisted to a fixed `splits.csv` so the split is identical across seeds |
| Repair budget | 703 initially trusted labels + 64 queried over 2 rounds — identical for the random-repair control |
| Calibration | temperature scaling fit on validation |
| Selective metrics | risk–coverage curve, AURC, coverage@τ, risk@τ |
| Hardware | CUDA (Colab); per-seed values in `seed_results.csv` |

Resolved config for the flagship arm:
[`artifacts/final_evidence/q1-ham10000-convnext-repair-final-e12-multiseed/resolved_base_config.yaml`](artifacts/final_evidence/q1-ham10000-convnext-repair-final-e12-multiseed/resolved_base_config.yaml)

## Quickstart — verified on macOS 15 / Python 3.11

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q        # 31 passed in ~31 s, CPU only, no dataset needed
```

An end-to-end smoke run on CIFAR-100 — 512 train / 128 val / 128 test images, 1 epoch,
EfficientNet-B0 **not** pretrained, CPU. Downloads ~169 MB the first time, then takes ~80 s:

```bash
python scripts/run_experiment.py --config configs/quick_cifar100.yaml
```

It writes `artifacts/runs/quick-cifar100/metrics.json`, checkpoints, `splits.csv`,
`noise_manifest.json` and plots. Test accuracy is ~1.5 % on 100 classes and `macro_auroc` is
`NaN` — that is the correct outcome for one epoch on 512 images from scratch. This path exists
to prove the pipeline runs, not to produce a number.

HAM10000 and ISIC 2019 are **not** in this repository — both have usage terms. Download them
yourself, then:

```bash
python scripts/prepare_ham10000.py \
  --metadata-csv <path>/HAM10000_metadata.csv \
  --image-dir <path>/images \
  --split-csv <path>/splits.csv \
  --report-json artifacts/ham10000_dataset_report.json

python scripts/run_multiseed_experiment.py \
  --config configs/q1_ham10000_convnext_repair.yaml \
  --seeds 42 52 62 72 82 --resume-existing
```

Then the external slice and the overlap audit:

```bash
python scripts/download_isic2019_external.py --output-root <path>/ISIC2019_external_test
python scripts/run_external_validation.py \
  --multiseed-run-dir artifacts/runs/q1-ham10000-convnext-repair-multiseed \
  --ground-truth-csv <path>/ISIC_2019_Test_GroundTruth.csv \
  --metadata-csv <path>/ISIC_2019_Test_Metadata.csv \
  --image-dir <path>/images --num-workers 0

python scripts/audit_ham10000_isic2019_overlap.py \
  --ham-metadata-csv <ham>/HAM10000_metadata.csv --ham-image-dir <ham>/images \
  --ham-split-csv <ham>/splits.csv \
  --isic-ground-truth-csv <isic>/ISIC_2019_Test_GroundTruth.csv \
  --isic-metadata-csv <isic>/ISIC_2019_Test_Metadata.csv \
  --isic-image-dir <isic>/images \
  --output-dir artifacts/overlap/ham10000-isic2019
```

The full HAM10000 multi-seed sweep needs a GPU. It was run in Colab with Drive-backed
persistence — see [`notebooks/trustquerynet_colab.ipynb`](notebooks/trustquerynet_colab.ipynb).
The arm-comparison and significance tables are regenerated by
`scripts/export_ablation_table.py` and `scripts/export_significance_table.py`.

## What this does not do

- **No arm wins.** Trusted repair does not beat the matched-budget random-repair control on
  the metrics this pipeline was built to improve (AUROC, AURC). Read the tables, not the
  first row.
- **5 seeds is the resolution limit.** The exact sign-flip permutation test cannot report a
  p-value below 0.0625 with 5 paired seeds, and the anchors (clean upper bound, GCE) were run
  on **3** seeds, not 5. No comparison here is statistically significant, and the README does
  not claim one is.
- **`deterministic: false`.** cuDNN determinism was not enforced, so an exact bit-for-bit
  rerun is not guaranteed even at a fixed seed. The persisted `splits.csv` fixes the data
  split; training randomness is not fully pinned.
- **The label noise is injected, not real.** A transition matrix over 7 classes at rate 0.2
  is a synthetic corruption model. Real dermatology label noise is not symmetric, not
  independent, and not known.
- **The 14,185 near-duplicate candidates were never adjudicated.** Exact-duplicate overlap is
  zero, but perceptual-hash candidates between HAM10000 and ISIC 2019 were only counted. Some
  external-validation leakage cannot be excluded.
- **One backbone, one dataset pair.** ConvNeXt-Tiny only. No SelectiveNet, DivideMix, SWAG or
  any other modern selective/noisy-label method is compared against as a verified result.
- **No clinician evaluation, no prospective study, no deployment claim.** An ECE of 0.20 on
  external data means this model must not be used to triage anything.
- Datasets are not redistributed here; HAM10000 and ISIC 2019 have their own licences.

## What is implemented

- lesion-level / group-aware HAM10000 splitting with persisted manifests
- symmetric and transition-matrix label noise
- `timm` backbones; cross-entropy, generalized cross-entropy, symmetric cross-entropy
- budgeted trusted-label repair loops **and** a deterministic matched-budget random-repair
  control and a clean-label upper bound
- temperature scaling; risk–coverage curves, AURC, coverage@τ, risk@τ
- multi-seed aggregation with per-seed CSV export
- external validation on the official ISIC 2019 test set, with ISIC→HAM label mapping
  (`AK`+`SCC`→`akiec`, `MEL`→`mel`, `NV`→`nv`, `BCC`→`bcc`, `BKL`→`bkl`, `DF`→`df`,
  `VASC`→`vasc`; `UNK` filtered)
- perceptual-hash overlap audit between the two datasets

## Layout

```text
trustquerynet/       package: data, noise, models, losses, repair, calibration, selective, metrics
configs/             12 YAML configs — every arm is a named, versioned config (see configs/README.md)
scripts/             run_experiment, run_multiseed_experiment, external validation, overlap audit, exporters
artifacts/
├── final_evidence/  per-arm multiseed dirs: aggregate_results.{json,csv,md}, seed_results.csv,
│                    multiseed_manifest.json, resolved_base_config.yaml
├── paper_tables/    internal_main, external_main, noisy_anchor, significance
└── overlap/         HAM10000 vs ISIC 2019 audit report
paper/               LaTeX manuscript sources + compiled PDFs (not peer-reviewed)
docs/                results tables, abstract, supplementary appendix
notebooks/           local + Colab notebooks
tests/               14 files, 31 tests
```

## License

MIT — see [`LICENSE`](LICENSE).
