# Complete cross-dataset pixel/hash audit v1

Freeze this protocol and source/input/runtime hashes locally before decoding the recovered external inputs. Publish after execution, explicitly as a local pre-execution freeze rather than public preregistration. Preserve all historical results and the earlier incomplete 14,185-candidate screen.

## Input provenance

HAM: recovered 10,015 images, the validated extraction receipt, collection metadata and persisted original split file. ISIC: the independent [official ISIC2019 test archive](https://challenge.isic-archive.com/data/) containing 8,238 images, with its original LICENSE and ATTRIBUTION retained privately. The challenge labels the data [CC BY-NC4.0](https://creativecommons.org/licenses/by-nc/4.0/); processing here is a noncommercial research audit, with no raw image redistribution. Credit the International Skin Imaging Collaboration and its contributing institutions; the archive's attribution notice remains authoritative. Source archive: `https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip`.

Official groundtruth and metadata CSV bytes must match the previously recovered CSVs. All external image names and individual sizes must match the complete Drive metadata inventory. No historical Drive image checksums are available, so this does **not** establish bit identity to the original Drive image snapshot. Record the newly downloaded official archive hash and per-image hashes.

Inspect all 8,238 external images for integrity; report the full external set and the historical mapped subset separately. Reproduce the existing mapping: exclude 2,047 UNK rows and map SCC into `akiec` alongside AK, yielding 6,191 rows. This coarsening is a declared experimental mapping, not a claim that SCC and AK are interchangeable diagnoses. No patient or lesion identifiers are present in the external metadata. Never substitute image IDs for independent patient IDs.

## Fixed measurements

1. Validate full receipt/metadata/split coverage without reconstructing splits. Verify every encoded SHA-256 and byte count before decoding.
2. Decode with Pillow, reject truncated/multiframe inputs and images above 50 million pixels. Apply EXIF orientation and convert to RGB, without ICC conversion or resize for canonical pixel hashing. Use the dimension-bound hash definition from HAM pixel-audit v1. Record orientation/ICC behavior.
3. Compare encoded-file SHA-256 and canonical decoded-pixel SHA-256 across datasets. Report exact pairs, distinct images, mapped-subset counts and original HAM split exposure. Do not infer a person's or lesion's identity from these quantities.
4. Compute 64-bit dHash from canonical RGB converted to L and resized9×8 with BILINEAR. Run `complete_radius` at radius4, including distance0 and cross-prefix neighbors, using the tested disjoint-bit-block search. Every candidate remains a separate image pair. Hash closeness alone is not confirmation of duplication.
5. Independently recompute the historical raw-orientation dHash and `legacy_prefix` screen on the mapped6,191 subset. Compare every pair-and-distance row with the recovered14,185-row CSV, retaining discrepancies. This reconciliation does not replace the new complete screen.

Wall bound:900seconds. Candidate bound:5,000,000 pairs. If either bound or image decoding fails, retain errors and report incomplete coverage; do not silently exclude failed inputs or present an incomplete set as complete. Correctness tests of the radius search are separate from measured dataset results.

## Outputs and interpretation

Per-image IDs/hashes/geometry, exact-match group members, candidate CSVs and error rows remain in a private directory outside the repository. Public outputs contain aggregate counts, source/input/runtime hashes and hashes of private receipts only.

Label non-exact perceptual candidates **unresolved**, not false positives, confirmed duplicates or diagnoses. Zero exact matches would not prove that patients are independent or that all transformed duplicates have been excluded. This audit measures input overlap properties; it performs no training, accuracy recomputation or claim of leakage-free external validation. Subsequent evaluations must preserve this limitation and preregister their own inclusion/exclusion policy.
