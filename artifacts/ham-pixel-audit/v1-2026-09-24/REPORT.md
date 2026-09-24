# HAM10000 input integrity and exact pixel audit

Audited **10015 images** from the recovered HAM10000 input snapshot. Successfully decoded: **10015**. Integrity/decode errors: **0**. This is a HAM-only input audit, not a new training run or cross-ISIC overlap result.

| Equality definition | Equal-hash groups | Images in those groups | Equal pairs | Cross-split groups |
| --- | ---: | ---: | ---: | ---: |
| Encoded file SHA-256 | 0 | 0 | 0 | 0 |
| Canonical decoded RGB SHA-256 | 2 | 4 | 2 | 0 |

Canonical pixels are fully decoded with Pillow, EXIF-transposed, then converted to RGB without resize or ICC color conversion. Dimensions are included in the digest. Equality means identical canonical arrays, not independent confirmation of lesion/patient identity. The historical training loader does not EXIF-transpose; orientation counts below make the distinction visible.

Geometry counts (canonical width×height): `{"600x450": 10015}`. Original modes: `{"RGB": 10015}`. EXIF transforms applied: 0. ICC profiles present: 0.

## Persisted split and lesion metadata

Recovered metadata has 7470 unique nonempty lesion IDs. Split file available: **True**. No missing split was reconstructed.

Split rows: 10015; counts: `{"test": 1485, "train": 7028, "val": 1502}`. Every persisted group ID matches the metadata lesion ID, and every image has one train/val/test assignment.

Metadata lesion groups spanning multiple splits: **0**. Encoded cross-split equal pairs: `{}`. Canonical-pixel cross-split equal pairs: `{}`.

This is the recovered persisted split referenced by the archived configuration paths. Its current hash is recorded, but the original experiments did not record an execution-time split checksum. Metadata lesion IDs do not independently establish patient identity.

## Scope and reproducibility

Run completed at `2026-09-24T11:30:24.523371+00:00` in 9.571 seconds. Python 3.12.13, Pillow 12.3.0, JPEG decoder 6.2. Local pre-execution freeze: `509a66d45f7a728daea66bf088b851c1391ad2e4a16827d85b0c1b62dcfbe92c`; public release occurs after execution.

- Every receipt-listed file is retained in the attempted denominator. Encoded bytes are checked against the extraction receipt before decoding; errors are counted, not silently excluded.
- Exact equality is distinct from perceptual similarity. dHash values were recorded privately, but no Hamming-radius screening or confirmation of near-duplicate candidates was performed in this audit.
- ISIC image bytes are unavailable locally; no cross-dataset encoded or pixel equality, no candidate rejection, and no clean external validation is established here.
- No model inference, retraining, accuracy improvement, clinical conclusion or diagnostic image assessment was performed.
- Per-image hashes, geometry, errors, duplicate group members and split/lesion IDs stay private. The public artifacts contain aggregate counts and receipt hashes only, without images, raw metadata, sample IDs or Drive paths.
