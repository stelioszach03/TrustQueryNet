# TrustQueryNet Final Results Tables

All tables below report calibrated test metrics from the corrected `e12` evidence slice with explicit `best_val_macro_f1` checkpoint selection.

## Internal Main Comparison

| Setting | Accuracy | Macro-F1 | ECE | Macro-AUROC | AURC | Coverage@0.5 | Risk@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Repair` | `0.8350 ± 0.0059` | `0.7152 ± 0.0216` | `0.0445 ± 0.0090` | `0.9382 ± 0.0133` | `0.0728 ± 0.0186` | `0.9525 ± 0.0074` | `0.1428 ± 0.0054` |
| `No repair` | `0.8321 ± 0.0071` | `0.7145 ± 0.0130` | `0.0356 ± 0.0075` | `0.9460 ± 0.0128` | `0.0622 ± 0.0093` | `0.9480 ± 0.0066` | `0.1449 ± 0.0078` |
| `Random repair` | `0.8319 ± 0.0051` | `0.7105 ± 0.0239` | `0.0356 ± 0.0071` | `0.9521 ± 0.0128` | `0.0588 ± 0.0145` | `0.9376 ± 0.0100` | `0.1402 ± 0.0107` |

## Noisy-Label Anchors

| Setting | Accuracy | Macro-F1 | ECE | Macro-AUROC | AURC | Coverage@0.5 | Risk@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Repair` | `0.8350 ± 0.0059` | `0.7152 ± 0.0216` | `0.0445 ± 0.0090` | `0.9382 ± 0.0133` | `0.0728 ± 0.0186` | `0.9525 ± 0.0074` | `0.1428 ± 0.0054` |
| `Clean upper` | `0.8521 ± 0.0055` | `0.7330 ± 0.0288` | `0.0389 ± 0.0176` | `0.9583 ± 0.0076` | `0.0502 ± 0.0095` | `0.9618 ± 0.0107` | `0.1306 ± 0.0089` |
| `GCE no repair` | `0.6774 ± 0.0012` | `0.1224 ± 0.0122` | `0.0268 ± 0.0381` | `0.5782 ± 0.1279` | `0.2399 ± 0.1059` | `0.9639 ± 0.0626` | `0.3044 ± 0.0327` |

## External Main Comparison

| Setting | Accuracy | Macro-F1 | ECE | Macro-AUROC | AURC | Coverage@0.5 | Risk@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Repair external` | `0.5692 ± 0.0145` | `0.4427 ± 0.0117` | `0.2000 ± 0.0253` | `0.8125 ± 0.0180` | `0.2804 ± 0.0299` | `0.8526 ± 0.0230` | `0.3805 ± 0.0228` |
| `No repair external` | `0.5630 ± 0.0078` | `0.4288 ± 0.0123` | `0.2016 ± 0.0123` | `0.8168 ± 0.0154` | `0.2749 ± 0.0183` | `0.8498 ± 0.0264` | `0.3838 ± 0.0073` |
| `Random repair external` | `0.5591 ± 0.0203` | `0.4311 ± 0.0328` | `0.2149 ± 0.0395` | `0.8114 ± 0.0337` | `0.2905 ± 0.0669` | `0.8654 ± 0.0383` | `0.3964 ± 0.0269` |

## Overlap Audit Summary

These are preserved historical `legacy_prefix` counts. The subsequently corrected
[complete-radius search](OVERLAP_SEARCH_V2.md) is algorithm-tested but has not
produced a new real-image result in this table.

| Audit item | Value |
| --- | ---: |
| HAM10000 samples | `10015` |
| ISIC 2019 mapped external samples | `6191` |
| Byte-identical encoded files (SHA256) | `0` |
| dHash candidates (non-exhaustive prefix screen) | `14185` |

Interpretation:

- The historical `0` count refers only to encoded-file SHA256 equality; decoded-pixel and lesion overlap remain unmeasured.
- The dHash screen is non-exhaustive: it requires a shared 16-bit prefix and keeps only distances 1 through 4, excluding distance-zero and different-prefix candidates. It neither confirms overlap nor clears leakage.

## Paired Significance Snapshot

Primary paper-facing significance reporting uses paired seed-level comparisons on calibrated macro-F1, with calibrated accuracy retained as a secondary endpoint. Full machine-readable outputs live under [artifacts/paper_tables/significance](../artifacts/paper_tables/significance).

| Comparison | Metric | Shared seeds | Delta (repair minus comparator) | 95% paired bootstrap CI | Exact sign-flip p |
| --- | --- | --- | ---: | --- | ---: |
| `Repair vs no repair` | `Internal calibrated macro-F1` | `42,52,62,72,82` | `0.0008` | `[-0.0231, 0.0217]` | `1.0000` |
| `Repair vs random repair` | `Internal calibrated macro-F1` | `42,52,62,72,82` | `0.0045` | `[-0.0112, 0.0262]` | `0.8750` |
| `Repair vs GCE no repair` | `Internal calibrated macro-F1` | `42,52,62` | `0.5918` | `[0.5552, 0.6332]` | `0.2500` |
| `Repair vs no repair` | `External calibrated macro-F1` | `42,52,62,72,82` | `0.0139` | `[-0.0044, 0.0281]` | `0.1875` |
| `Repair vs random repair` | `External calibrated macro-F1` | `42,52,62,72,82` | `0.0117` | `[-0.0097, 0.0329]` | `0.4375` |

Interpretation:

- the main repair claim remains modest rather than decisive
- repair is clearly separated from GCE on effect size, but that anchor uses only the shared three-seed subset
- the no-repair and random-repair baselines remain competitive under both internal and external seed-paired reporting
