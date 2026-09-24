# HAM-only input integrity and exact pixel audit — v1

This protocol is frozen locally before image decoding. It is published after the run; it is not public preregistration. The audited inputs are the recovered 10,015-image HAM10000 snapshot, its exact extraction receipt, recovered collection metadata and, if supplied, the persisted original `splits.csv` referenced by archived configurations. Original artifacts stay unchanged.

## Inputs and freeze

- Require 10,015 unique receipt filenames, exact metadata-ID coverage, regular local files only and no extra files in the image directory.
- Freeze SHA-256 of the complete extraction receipt, ordered per-image receipt manifest, metadata CSV, optional split CSV, audit script and this protocol. The extraction receipt contains encoded-byte SHA-256 and size for each image.
- The recovered metadata schema uses `isic_id` and `lesion_id`. Do not infer patient IDs or reconstruct train/validation/test assignments from the metadata, near-duplicate candidates or a new random seed.
- If a persisted split file is supplied, require one assignment per metadata image, no unknown/duplicate IDs, only `train/val/test`, full coverage and `group_id` agreement with the metadata lesion ID. Record any lesion groups that span splits; do not silently repair them. A recovered split file and referenced configuration path do not prove an original execution-time hash that was never recorded.
- Freeze Python/Pillow/JPEG-decoder versions, OS/architecture, source commit context and a local UTC timestamp before decoding. Source hashes are authoritative for this new script, which may be committed after execution.

## Per-image measurements

Process all receipt-listed images in sorted filename order, CPU only, with a 600-second wall-clock bound and a 10-million-pixel per-image limit. First verify each current encoded file against its frozen size/SHA-256 receipt. Then decode with Pillow (`LOAD_TRUNCATED_IMAGES=False`); treat decompression-bomb warnings as failures and reject multiframe inputs.

Canonical array: full decoder output → `ImageOps.exif_transpose` → `.convert('RGB')`. Do not resize the canonical array or apply ICC color-profile conversion. Hash the domain separator `trustquery-canonical-rgb-v1\0`, big-endian unsigned 64-bit width and height, then row-major RGB bytes. This includes geometry so differently shaped arrays cannot collide merely because their byte strings match. Record original mode/geometry, canonical geometry, EXIF orientation, whether orientation was transformed and whether an ICC profile exists. JPEG decoder versions can influence exact pixels; preserve the frozen runtime.

The existing training loader uses `.convert('RGB')` without EXIF transpose. This audit's canonical orientation policy is explicitly different; record how many actual images it affects rather than claiming exact equivalence to training preprocessing.

Also record dHash privately: canonical RGB → grayscale L → 9×8 bilinear resize → 64 row-major comparisons of left pixel > right pixel. These hashes are descriptive inputs for potential later analysis. This audit performs **no Hamming-radius screening**, no cross-ISIC comparison and no near-duplicate adjudication.

## Aggregation and errors

Report encoded-byte equality and canonical decoded-pixel equality separately: unique hashes, equal-hash groups (size ≥2), images in those groups, excess copies, pair counts and metadata lesion-ID disagreement. Exact canonical equality means equal decoded arrays under this definition, not a diagnosis or verified patient/lesion identity.

When validated persisted splits exist, report exact-equality groups/pairs spanning splits and a breakdown by split pair. Otherwise report these quantities as unmeasured. Metadata lesion-group overlap is a separate result from pixel overlap.

Keep every attempted image in the denominator. Record all integrity/decode errors privately by image and publicly only as aggregate counts/types. Never silently omit failures, invent pixels, replace files, regenerate splits, or alter historical metrics. No model inference, retraining or accuracy claim is part of the audit.

## Privacy and outputs

Private output must be outside the public repository: per-image IDs, lesion/split membership, encoded and decoded hashes, geometry, dHash and error records; exact-duplicate group members. Public output contains only aggregate counts, frozen source/input hashes, the protocol and hashes of private receipts. No image pixels, raw metadata, patient/sample IDs, Drive URLs or local source paths are published.

Reproduction requires the same lawfully obtained snapshot and matching hashes:

The standalone audit needs Pillow only (`Pillow==12.3.0` for this run), alongside Python 3.12.13. It does not import the training stack. Runtime checks intentionally reject a different frozen environment; a port to another decoder/platform should use a separately declared freeze and retain the original result.

```sh
python scripts/audit_ham_pixels.py --image-dir /private/ham_images \
  --metadata-csv /private/HAM10000_metadata.csv --split-csv /private/splits.csv \
  --extraction-receipt /private/HAM_EXTRACTION_RECEIPT.json --freeze /private/ham-freeze.json
python scripts/audit_ham_pixels.py --image-dir /private/ham_images \
  --metadata-csv /private/HAM10000_metadata.csv --split-csv /private/splits.csv \
  --extraction-receipt /private/HAM_EXTRACTION_RECEIPT.json --run /private/ham-freeze.json \
  --private-output /private/ham-pixel-records --public-output artifacts/ham-pixel-audit/v1
```

Omitting `--split-csv` explicitly disables split claims. Output directories must be fresh. The public aggregate release is reviewed separately after execution; the unresolved cross-ISIC study remains unresolved even if this HAM-only audit finds no exact duplicates.
