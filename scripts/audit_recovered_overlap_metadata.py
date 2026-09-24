#!/usr/bin/env python3
"""Frozen read-only CSV consistency audit; never adjudicates image equality.

Raw image/lesion IDs, diagnoses and Drive identifiers are not written to outputs.
Published output contains counts, declared mappings, source/input hashes only.
"""

from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

FILES = (
    "HAM10000_metadata.csv",
    "ISIC_2019_Test_Metadata.csv",
    "ISIC_2019_Test_GroundTruth.csv",
    "near_duplicate_candidates.csv",
    "overlap_report.json",
)
CLASSES = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK")
PROTOCOL = "trustquery-recovered-metadata-consistency-v1"
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_mapping(relative, name):
    tree = ast.parse((ROOT / relative).read_text())
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(n, ast.Name) and n.id == name for n in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("Expected explicit loader mapping unavailable")


def file_manifest(directory):
    return [
        {
            "file": name,
            "bytes": (directory / name).stat().st_size,
            "sha256": sha(directory / name),
        }
        for name in FILES
    ]


def freeze(directory):
    actual = file_manifest(directory)
    recovery = {
        row["file"]: row
        for row in json.loads((directory / "FILE_HASHES.json").read_text())
    }
    if any(row["sha256"] != recovery[row["file"]]["sha256"] for row in actual):
        raise ValueError("Recovered input bytes differ from recovery checksums")
    plan = {
        "protocol": PROTOCOL,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "audit_source_sha256": sha(Path(__file__)),
        "inputs": actual,
        "loader_sources": {
            name: sha(ROOT / name)
            for name in (
                "trustquerynet/data/ham10000_isic.py",
                "trustquerynet/data/isic2019.py",
            )
        },
        "ham_mapping": source_mapping(
            "trustquerynet/data/ham10000_isic.py", "ISIC_TO_HAM10000_LABEL"
        ),
        "external_mapping": source_mapping(
            "trustquerynet/data/isic2019.py", "ISIC2019_TO_HAM10000_LABEL"
        ),
        "ham_vascular_rule": "Unmapped diagnosis_3 and case-insensitive 'Vascular' substring in diagnosis_2 maps to vasc, matching existing loader.",
        "checks": [
            "row/schema/unique image IDs",
            "candidate pair/cardinality/distance/split consistency",
            "candidate labels and group IDs reconcile with existing loader rules",
            "UNK exclusion and SCC-to-akiec mapping reproduce historical external count",
            "explicit lesion identifier availability; no fallback image ID treated as lesion ID",
        ],
        "outputs": "Aggregate counts, fixed mappings, input/source hashes only. No raw identifiers or demographics.",
        "excluded": [
            "image decoding",
            "diagnostic adjudication",
            "patient identity inference",
            "model training or performance recomputation",
            "claim of absent leakage",
        ],
    }
    plan["sha256"] = digest(plan)
    return plan


def read_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError("Required input schema fields missing")
        # Keep only fields needed for the declared audit; never publish these rows.
        return [{key: row[key] for key in required} for row in reader]


def audit(directory, frozen):
    copy = dict(frozen)
    expected = copy.pop("sha256")
    if (
        digest(copy) != expected
        or frozen["protocol"] != PROTOCOL
        or sha(Path(__file__)) != frozen["audit_source_sha256"]
    ):
        raise ValueError("Frozen plan/source mismatch")
    if file_manifest(directory) != frozen["inputs"]:
        raise ValueError("Input bytes changed after freeze")
    if any(
        sha(ROOT / name) != value for name, value in frozen["loader_sources"].items()
    ):
        raise ValueError("Loader source changed after freeze")
    ham = read_csv(
        directory / FILES[0], ("isic_id", "lesion_id", "diagnosis_2", "diagnosis_3")
    )
    external_meta = read_csv(directory / FILES[1], ("image",))
    external = read_csv(directory / FILES[2], ("image", *CLASSES))
    candidates = read_csv(
        directory / FILES[3],
        (
            "match_type",
            "ham_sample_id",
            "ham_group_id",
            "ham_label_name",
            "ham_split",
            "isic_sample_id",
            "isic_group_id",
            "isic_label_name",
            "hamming_distance",
        ),
    )
    old = json.loads((directory / FILES[4]).read_text())
    ham_by_id = {row["isic_id"]: row for row in ham}
    ext_by_id = {row["image"]: row for row in external}
    metadata_ids = {row["image"] for row in external_meta}
    ham_labels, ext_labels, native_labels = {}, {}, {}
    for row in ham:
        label = frozen["ham_mapping"].get(row["diagnosis_3"])
        if label is None and "vascular" in row["diagnosis_2"].lower():
            label = "vasc"
        ham_labels[row["isic_id"]] = label
    invalid_onehot = 0
    for row in external:
        values = [float(row[name]) for name in CLASSES]
        active = [name for name, value in zip(CLASSES, values) if value == 1]
        if any(value not in (0, 1) for value in values) or len(active) != 1:
            invalid_onehot += 1
            continue
        native_labels[row["image"]] = active[0]
        ext_labels[row["image"]] = frozen["external_mapping"][active[0]]
    mapped = {key for key, value in ext_labels.items() if value is not None}
    distances, split_pairs, ham_ids_by_split, ham_groups_by_split, isic_ids_by_split = (
        Counter(),
        Counter(),
        defaultdict(set),
        defaultdict(set),
        defaultdict(set),
    )
    candidate_ham_ids, candidate_isic_ids, pairs = set(), set(), set()
    split_by_ham, split_by_lesion = defaultdict(set), defaultdict(set)
    checks = Counter()
    confusion = Counter()
    for row in candidates:
        hid, iid = row["ham_sample_id"], row["isic_sample_id"]
        pair = (hid, iid)
        checks["duplicate_candidate_pairs"] += pair in pairs
        pairs.add(pair)
        candidate_ham_ids.add(hid)
        candidate_isic_ids.add(iid)
        distance = int(row["hamming_distance"])
        distances[distance] += 1
        checks["distance_outside_recorded_1_to_4"] += not 1 <= distance <= 4
        checks["unexpected_match_type"] += row["match_type"] != "dhash_near_duplicate"
        checks["unknown_ham_ids"] += hid not in ham_by_id
        checks["unknown_external_ids"] += iid not in ext_by_id
        checks["external_candidates_outside_mapped_slice"] += iid not in mapped
        checks["ham_label_mismatch"] += row["ham_label_name"] != ham_labels.get(hid)
        checks["external_label_mismatch"] += row["isic_label_name"] != ext_labels.get(
            iid
        )
        checks["ham_group_mismatch"] += row["ham_group_id"] != ham_by_id.get(
            hid, {}
        ).get("lesion_id")
        checks["external_group_not_image_id"] += row["isic_group_id"] != iid
        checks["unexpected_ham_split"] += row["ham_split"] not in (
            "train",
            "val",
            "test",
        )
        split = row["ham_split"]
        split_pairs[split] += 1
        ham_ids_by_split[split].add(hid)
        ham_groups_by_split[split].add(row["ham_group_id"])
        isic_ids_by_split[split].add(iid)
        split_by_ham[hid].add(split)
        split_by_lesion[row["ham_group_id"]].add(split)
        confusion[(row["ham_label_name"], row["isic_label_name"])] += 1
    checks.update(
        {
            "duplicate_ham_image_ids": len(ham) - len(ham_by_id),
            "duplicate_external_image_ids": len(external) - len(ext_by_id),
            "duplicate_external_metadata_ids": len(external_meta) - len(metadata_ids),
            "external_groundtruth_without_metadata": len(set(ext_by_id) - metadata_ids),
            "external_metadata_without_groundtruth": len(metadata_ids - set(ext_by_id)),
            "invalid_external_onehot_rows": invalid_onehot,
            "unmapped_ham_labels": sum(value is None for value in ham_labels.values()),
            "candidate_ham_image_conflicting_splits": sum(
                len(value) > 1 for value in split_by_ham.values()
            ),
            "candidate_ham_lesion_conflicting_splits": sum(
                len(value) > 1 for value in split_by_lesion.values()
            ),
        }
    )
    with (directory / FILES[1]).open(newline="", encoding="utf-8-sig") as stream:
        external_fields = csv.DictReader(stream).fieldnames
    counts_reconcile = (
        len(ham) == old["ham10000_samples"]
        and len(mapped) == old["isic2019_external_samples"]
        and len(candidates) == old["near_duplicate_candidate_count"]
    )
    findings = {
        "protocol": PROTOCOL,
        "frozen_plan_sha256": frozen["sha256"],
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "audit_source_sha256": frozen["audit_source_sha256"],
        "inputs": frozen["inputs"],
        "status": "metadata_consistency_checks_passed"
        if not any(checks.values()) and counts_reconcile
        else "metadata_inconsistency_found",
        "ham_rows": len(ham),
        "ham_unique_image_ids": len(ham_by_id),
        "ham_explicit_lesion_ids": len(
            {row["lesion_id"] for row in ham if row["lesion_id"]}
        ),
        "external_groundtruth_rows": len(external),
        "external_metadata_rows": len(external_meta),
        "external_native_class_counts": dict(
            sorted(Counter(native_labels.values()).items())
        ),
        "external_mapped_class_counts": dict(
            sorted(Counter(v for v in ext_labels.values() if v is not None).items())
        ),
        "external_mapped_count": len(mapped),
        "external_strict_common_seven_without_scc": sum(
            v not in ("SCC", "UNK") for v in native_labels.values()
        ),
        "mapping_note": "Existing author-defined mapping merges SCC into akiec with AK; 8238 - 2047 UNK = 6191, including 165 SCC. Native seven-class-only slice would be 6026. Historical scores are not recomputed or reinterpreted as that different slice.",
        "candidate_rows": len(candidates),
        "candidate_unique_pairs": len(pairs),
        "candidate_unique_ham_images": len(candidate_ham_ids),
        "candidate_unique_external_images": len(candidate_isic_ids),
        "recorded_distance_histogram": dict(sorted(distances.items())),
        "recorded_ham_split_coverage": {
            split: {
                "candidate_pairs": split_pairs[split],
                "unique_ham_images": len(ham_ids_by_split[split]),
                "unique_ham_lesions": len(ham_groups_by_split[split]),
                "unique_external_images": len(isic_ids_by_split[split]),
            }
            for split in sorted(split_pairs)
        },
        "split_scope": "Recorded splits in recovered candidate CSV only; no full original split manifest or seed provenance was recovered/validated by this audit.",
        "candidate_label_discordant_pairs": sum(
            count for (a, b), count in confusion.items() if a != b
        ),
        "candidate_label_pair_counts": [
            {"ham_label": a, "external_mapped_label": b, "pairs": count}
            for (a, b), count in sorted(confusion.items())
        ],
        "violations": dict(sorted(checks.items())),
        "historical_counts_reconcile": counts_reconcile,
        "external_explicit_lesion_id_column_present": "lesion_id" in external_fields,
        "external_candidate_group_ids_are_image_id_fallbacks": checks[
            "external_group_not_image_id"
        ]
        == 0,
        "cross_dataset_lesion_comparison": None,
        "decoded_pixel_equality_comparison": None,
        "historical_byte_hash_zero_recomputed": False,
        "images_decoded": 0,
        "network_requests": 0,
        "raw_inputs_modified": False,
        "interpretation": "The recovered candidate/metadata records are internally consistent if checks pass. Distances are recorded values, not recomputed from pixels. All candidate pairs remain unadjudicated; label concordance or discordance does not establish duplication or its absence. Missing external lesion IDs prevent a compatible explicit-lesion comparison. No leakage-free or patient-independence claim.",
    }
    # Reading and hashing must not mutate any source inputs.
    if file_manifest(directory) != frozen["inputs"]:
        raise ValueError("Input bytes changed during read-only audit")
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.freeze:
        result = freeze(args.input_dir)
    else:
        if args.frozen_plan is None:
            raise ValueError("An existing frozen plan is required")
        result = audit(args.input_dir, json.loads(args.frozen_plan.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": result.get("status", "plan_frozen"),
                "images_decoded": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
