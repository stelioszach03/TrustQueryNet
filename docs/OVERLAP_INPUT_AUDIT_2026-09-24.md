# Cross-dataset overlap: bounded input audit

**Historical local-only inventory. Superseded for metadata availability by the
[recovered CSV audit](OVERLAP_METADATA_AUDIT_2026-09-24.md). No image adjudication
result is implied by either inventory.**

The current checkout and original documented local project were inspected for the
HAM10000 and ISIC 2019 images, metadata, split manifest and row-level candidate
CSVs. The original project's `data/` directory contains only CIFAR-100. The two
dermoscopy datasets and the candidate list are absent from both checked roots.
The historical summary points to Colab paths under
`/content/drive/MyDrive/TrustQueryNet/`; those files are not available locally.
The machine-readable [input inventory](../artifacts/overlap-input-audit/2026-09-24/input_inventory.json)
records paths, existence checks and source hashes. Its null measurements mean
unmeasured, never zero.

This local inventory preceded authenticated recovery from private storage. The
source metadata and 14,185-pair candidate CSV were subsequently recovered and
their counts/mappings reconciled by a separate frozen read-only audit. Its
aggregate results are linked above. This original inventory receipt is preserved
unchanged as a record of the paths checked at that time; it is not a global
claim that the source inputs do not exist.

At the time of this local inventory, the stored counts were historical: 10,015 HAM10000
images, 6,191 mapped external images, zero encoded-file SHA256 matches and 14,185
coarse dHash candidate pairs. No image was decoded or uploaded, no lesion or
patient identity was inferred, and no original data, paper table or historical
overlap artifact was changed.

## What the historical code establishes

Inspection of the historical version of `scripts/audit_ham10000_isic2019_overlap.py`
(base commit `46f8311d74ce2e4709b9d6700591d474890d9d39`, source hash in the receipt)
establishes two limits
that matter when interpreting its existing summary:

1. `sha256_file` hashes the **encoded file bytes**. Its zero matches do not prove
   zero identical decoded-pixel images: different metadata or file encodings can
   differ while representing the same pixels. The stored output cannot resolve
   decoded-pixel equality without the image files.
2. The near-duplicate loop compares only hashes with the same first 16 bits and
   retains `0 < distance <= 4`. It therefore omits equal dHashes (`distance=0`)
   and other valid low-distance pairs with a differing prefix. For example, the
   integers `0x0000000000000000` and `0x8000000000000000` have Hamming distance one
   but different prefixes. This is a deterministic algorithm counterexample,
   not an assertion about any actual image pair. The 14,185 count is a
   non-exhaustive candidate screen, not the total number of all pairs within the
   stated radius and not evidence that overlap has been excluded.

The dataset loader's `group_id` may fall back to `sample_id` when lesion metadata
is absent. Such fallback IDs must not be treated as confirmed lesion IDs across
datasets. Matching explicit lesion identifiers would also require confirming the
identifier namespace and source metadata provenance; absence or different IDs
alone would not establish different lesions.

## Exact inputs needed to resolve objective checks

- `data/ham10000/HAM10000_metadata.csv` and its corresponding `images/` directory.
- `data/ham10000/splits.csv`, to determine whether a confirmed overlap touches
  training, validation or test; required for leakage-impact reporting.
- `data/isic2019_external_test/ISIC_2019_Test_GroundTruth.csv`,
  `ISIC_2019_Test_Metadata.csv`, and the corresponding `images/` directory.
- Historical `near_duplicate_candidates.csv` for exact reconciliation to the
  14,185 reported pairs, or a newly frozen complete candidate-generation run if
  that list is unavailable.
- Original source/version information for metadata and lesion ID namespaces.

With those inputs, a new frozen read-only audit can hash canonical decoded RGB
pixels **including image dimensions**, record the exact decoding library and
orientation/color handling, separately compare explicit compatible lesion IDs,
and classify each available candidate as objectively matched or unresolved.
Neither nonmatching hashes nor nonmatching IDs resolve visual near-duplicates.
No diagnostic judgments, demographic matching or patient identity guessing are
part of this work. A complete low-radius hash search must include distance zero
and must not silently discard different-prefix candidates.

No training, external validation rerun, performance recomputation or broad
leakage-free claim is justified by this input inventory. Historical results stay
unchanged, with the unresolved overlap limitation retained.

## Reproduce the bounded inventory

```sh
python scripts/inventory_overlap_inputs.py \
  --original-root /path/to/original/TrustQueryNet \
  --output /new/input_inventory.json
```

This command checks only supplied/documented paths, reads the existing public
summary and audit source, makes no network requests, and refuses to overwrite an
existing output. It does not run a new image overlap analysis.
