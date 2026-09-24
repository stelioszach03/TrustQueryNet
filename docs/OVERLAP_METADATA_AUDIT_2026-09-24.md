# Recovered overlap metadata: deterministic consistency audit

**Result: recovered CSV consistency checks passed. Image duplication and
cross-dataset lesion independence remain unmeasured.**

After the initial local-only inventory, the historical candidate CSV and source
metadata were recovered from the owner's authenticated private storage. A
[frozen audit plan](../artifacts/overlap-metadata-audit/2026-09-24/frozen_plan.json)
recorded input hashes, existing loader mappings and audit-source hash before the
read-only run. [Aggregate results](../artifacts/overlap-metadata-audit/2026-09-24/metadata_audit.json)
contain no image identifiers, lesion identifiers, demographics or private storage
identifiers. The original local inventory and historical results remain intact.

## What was actually verified

- All **14,185 candidate rows are unique pairs**, covering **1,143 HAM images**
  and **919 external images**. Every image ID exists in the corresponding
  recovered metadata; every external candidate belongs to the mapped slice.
- Candidate labels agree with the repository's existing label mapping. Candidate
  HAM group IDs agree with explicit lesion IDs. HAM metadata contains **10,015
  images and 7,470 explicit lesion IDs**.
- External ground truth and metadata each contain **8,238 unique image IDs**,
  with complete ID agreement. Every ground-truth row is valid one-hot data.
- Recorded distances have counts **461 / 1,725 / 4,159 / 7,840** at distances
  **1 / 2 / 3 / 4**. These are values recovered from the historical CSV; the
  image hashes were not recomputed from pixels.
- There are no repeated candidate pairs, unknown image IDs, label mismatches,
  unexpected split labels, or conflicting recorded splits for candidate HAM
  images or lesions. This validates the candidate CSV's internal consistency,
  not the full original split manifest or every training seed.

| Recorded HAM split | Candidate pairs | Unique HAM images | Unique HAM lesions | Unique external images |
| --- | ---: | ---: | ---: | ---: |
| Train | 10,073 | 805 | 718 | 831 |
| Validation | 2,159 | 177 | 161 | 494 |
| Test | 1,953 | 161 | 149 | 444 |

External images can appear against more than one HAM split, so the external-image
column is not additive. Candidate presence is not confirmed duplication or
leakage. A full split manifest with its seed provenance is still needed before
attributing any subsequently confirmed image match to specific training runs.

## Two material interpretation findings

**The external metadata has no `lesion_id` column.** All 14,185 candidate external
`group_id` values equal their image IDs, matching the loader's fallback behavior.
These values are not independently documented lesion identities. A compatible
cross-dataset lesion-ID comparison therefore cannot be performed from these
recovered CSVs; its result is null, not zero. No patient identity inference was
attempted.

**The historical external count depends on a taxonomy merge.** The existing
mapping excludes 2,047 `UNK` rows and merges **165 `SCC` rows into `akiec`** along
with **374 `AK` rows**, producing 539 mapped `akiec` samples and **6,191 total**.
Keeping only the seven native shared class labels and excluding SCC as well as
UNK would yield **6,026**, which is a different evaluation slice. Historical
scores have not been recomputed and must not be described as scores on that
alternative slice. This audit reproduces the declared software mapping; it does
not independently validate its clinical appropriateness.

The **9,108 label-discordant candidate pairs** are still unadjudicated. Label
agreement or disagreement neither proves nor excludes an image duplicate.

## Scope and remaining measurement boundaries

The old zero count measured SHA256 equality of **encoded file bytes**. It was not
recomputed here, and it does not establish zero identical decoded-pixel images.
The recovered 14,185-pair list comes from the historical non-exhaustive dHash
screen: matching first 16 bits and distances 1-4 only. It excludes distance-zero
and different-prefix low-distance pairs, so recovery does not make that search
complete.

The subsequently [corrected search](OVERLAP_SEARCH_V2.md) uses an exact block index
and includes all pairs within the specified Hamming radius, including distance
zero. Its synthetic algorithm tests do not constitute a new real-image audit and
do not change the recovered historical 14,185-pair list.

Images were being recovered separately when this CSV audit ran. **Zero images
were decoded by this audit.** Decoded-pixel equality, compatible cross-dataset
lesion identity, patient independence and clinical judgments remain outside its
measured results. No model was trained, no validation performance was recomputed,
no source data was modified and no raw identifiers or images were published.

## Reproduce with private inputs

```sh
python scripts/audit_recovered_overlap_metadata.py --freeze \
  --input-dir /private/recovered-inputs --output /new/frozen_plan.json
python scripts/audit_recovered_overlap_metadata.py \
  --input-dir /private/recovered-inputs --frozen-plan /new/frozen_plan.json \
  --output /new/metadata_audit.json
```

The freeze verifies each of the five source files against the recovery checksum
manifest. Execution rejects changed source, mappings or input hashes, performs
the declared checks without network requests, verifies unchanged input bytes
after reading, and refuses to overwrite its output. The audit script is identified
by its exact source hash; the repository commit field records the base checkout
at preparation time, not a claim of public preregistration or clinical validation.
