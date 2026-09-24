# Cross-dataset input audit — 24 September 2026

**All 10,015 HAM and 8,238 official ISIC images decoded successfully, with zero errors.** There were **zero cross-dataset encoded-file matches and zero canonical decoded-RGB matches**. This does not establish independent patients or exclude transformed duplicates.

| Screen | Historical mapped external subset (6,191 images) | All external images (8,238) |
| --- | ---: | ---: |
| Historical same-prefix, nonzero-distance screen | 14,185 | Not part of the historical study |
| New complete 64-bit dHash radius≤4 screen | 29,295 | 37,712 |
| Included distance-zero hash pairs | 63 | 80 |
| External images appearing in any candidate pair | 1,455 | 1,964 |
| Candidates confirmed by exact canonical pixels | 0 | 0 |

The new mapped-subset screen adds **15,110 pairs** omitted by the historical prefix/nonzero restriction. The historical screen was independently recomputed: all **14,185 pair-and-distance rows** match the recovered original CSV, with no missing or additional rows. Historical result files and counts remain unchanged.

Every non-exact perceptual candidate remains **unresolved**. dHash equality or proximity is not proof of duplicate images, the same lesion, or the same person. Nonmatching hashes likewise do not establish independence. A separate blockwise exhaustive comparison of all **82,503,570 hash pairs** reproduced the complete candidate set exactly; this validates hash-search completeness, not medical identity.

The full-set candidate pairs touch HAM train/validation/test images 26,590/6,025/5,097 times respectively. These are pair counts, not confirmed leakage counts. The 1,455 mapped external images involved in any candidate define a possible conservative sensitivity exclusion, leaving4,736; that subset must not be called patient-independent or objectively clean.

## Definitions and input provenance

Canonical hashing fully decodes with Pillow, applies EXIF orientation, converts to RGB without resize/ICC conversion, and includes dimensions in the SHA-256 input. No image required EXIF transformation or had an ICC profile in this run. Perceptual hashes use grayscale 9×8 bilinear downsampling and 64 left>right comparisons, with radius 4 including zero and cross-prefix neighbors. Errors would remain in the requested denominator; none occurred.

ISIC input was reacquired from the [official challenge distribution](https://challenge.isic-archive.com/data/), licensed [CC BY-NC4.0](https://creativecommons.org/licenses/by-nc/4.0/). The official groundtruth/metadata CSVs are byte-identical to the recovered copies, and all 8,238 image names/individual sizes match the earlier Drive inventory. The official archive SHA-256 is `080a86308719d0da651ef655498fcd7c41d441a43ea98e27add2e49add498162`. There are no historical Drive image checksums, so historical image-byte identity is not claimed. Original attribution/license notices are retained privately; no images are redistributed here.

The 6,191 mapped subset excludes UNK and follows the existing SCC/AK→akiec mapping, which is an experimental label coarsening, not a claim of diagnostic equivalence. External metadata lacks lesion/patient identifiers, so those identities were not inferred from image IDs.

## Reproduction and scope

The local pre-execution freeze is `975b0b911e616eaab1441e75459e196d3091fcd049443927178807af63c5f61e`. It records source, inputs and Python/Pillow/JPEG runtime hashes; public release follows execution. The audit completed in 58.652 seconds. [Protocol](../../../docs/CROSS_PIXEL_AUDIT_PROTOCOL_V1.md), [aggregate receipt](summary.json), [independent verification](independent-reconciliation.json).

Raw images, metadata, per-image hashes and candidate IDs remain private. This run performs no training, no new classification accuracy evaluation, no manual diagnostic adjudication and no retrospective adjustment to the historical paper tables.
