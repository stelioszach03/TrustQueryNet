#!/usr/bin/env python3
"""Frozen private-image audit with aggregate-only public output; no training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import warnings

from PIL import Image, ImageFile, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trustquerynet.overlap_hash_search import iter_hamming_matches  # noqa: E402
from audit_ham_pixels import canonical_rgb_hash, dhash, digest, metadata_records, runtime, sha_file, split_records  # noqa: E402

PROTOCOL = "trustquery-cross-pixels-complete-radius-v1"
ISIC_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc", "SCC": "akiec", "UNK": None}
HAM_MAP = {"Basal cell carcinoma": "bcc", "Dermatofibroma": "df", "Melanoma, NOS": "mel", "Nevus": "nv", "Pigmented benign keratosis": "bkl", "Solar or actinic keratosis": "akiec", "Squamous cell carcinoma, NOS": "akiec"}
INPUTS = {"ham_receipt": "HAM_EXTRACTION_RECEIPT.json", "isic_receipt": "ISIC_OFFICIAL_EXTRACTION_RECEIPT.json", "ham_metadata": "HAM10000_metadata.csv", "splits": "splits.csv", "isic_ground_truth": "ISIC_2019_Test_GroundTruth.csv", "isic_metadata": "ISIC_2019_Test_Metadata.csv", "historical_candidates": "near_duplicate_candidates.csv", "official_download": "ISIC_OFFICIAL_DOWNLOAD_RECEIPT.json"}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def source_hashes():
    names = ("scripts/audit_cross_dataset_pixels.py", "scripts/audit_ham_pixels.py", "trustquerynet/overlap_hash_search.py", "docs/CROSS_PIXEL_AUDIT_PROTOCOL_V1.md")
    return {name: sha_file(ROOT / name) for name in names}


def load_inputs(directory):
    receipts = {key: json.loads((directory / INPUTS[key]).read_text()) for key in ("ham_receipt", "isic_receipt")}
    official = json.loads((directory / INPUTS["official_download"]).read_text())
    if official["archive_url"] != "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip" or not all(row["byte_identical_to_recovered_drive_csv"] for row in official["metadata_checks"]):
        raise ValueError("Official acquisition provenance mismatch")
    _, ham_meta = metadata_records(directory / INPUTS["ham_metadata"])
    splits, split_info = split_records(directory / INPUTS["splits"], ham_meta)
    ham_labels = {}
    for row in csv_rows(directory / INPUTS["ham_metadata"]):
        label = HAM_MAP.get(row["diagnosis_3"])
        if label is None and "vascular" in row["diagnosis_2"].lower():
            label = "vasc"
        if label is None:
            raise ValueError("Unknown HAM metadata label")
        ham_labels[row["isic_id"]] = label
    external = {}
    for row in csv_rows(directory / INPUTS["isic_ground_truth"]):
        active = [label for label in ISIC_MAP if float(row[label]) == 1.0]
        if len(active) != 1 or row["image"] in external:
            raise ValueError("Ambiguous external label or duplicate sample")
        external[row["image"]] = {"source_class": active[0], "mapped_label": ISIC_MAP[active[0]]}
    external_meta = csv_rows(directory / INPUTS["isic_metadata"])
    if len(external_meta) != len(external) or {r["image"] for r in external_meta} != set(external):
        raise ValueError("External metadata/groundtruth coverage mismatch")
    if any("lesion_id" in row or "patient_id" in row for row in external_meta):
        raise ValueError("Unexpected identity schema; review namespace before use")
    rows = {}
    for name, count, folder, receipt_key in (("ham", 10015, "ham_images", "ham_receipt"), ("isic", 8238, "isic_images_official", "isic_receipt")):
        receipt = receipts[receipt_key]
        if receipt["status"] != "complete" or len(receipt["files"]) != count:
            raise ValueError("Incomplete extraction receipt")
        records = {item["name"]: item for item in receipt["files"]}
        if len(records) != count or any(Path(n).name != n or "\\" in n for n in records):
            raise ValueError("Invalid receipt filenames")
        image_dir = directory / folder
        if image_dir.is_symlink() or {p.name for p in image_dir.iterdir()} != set(records):
            raise ValueError("Image directory differs from receipt")
        for filename in records:
            if (image_dir / filename).is_symlink() or not (image_dir / filename).is_file():
                raise ValueError("Nonregular image input")
        metadata_ids = set(ham_meta) if name == "ham" else set(external)
        if {Path(n).stem for n in records} != metadata_ids:
            raise ValueError("Metadata/image identity coverage mismatch")
        rows[name] = [records[n] for n in sorted(records)]
    historical = csv_rows(directory / INPUTS["historical_candidates"])
    history_pairs = {(r["ham_sample_id"], r["isic_sample_id"], int(r["hamming_distance"])) for r in historical}
    if len(historical) != len(history_pairs) or len(history_pairs) != 14185:
        raise ValueError("Historical candidate inventory mismatch")
    provenance = {"files_sha256": {key: sha_file(directory / name) for key, name in INPUTS.items()}, "ham_images": 10015, "isic_images": 8238,
        "external_mapped_images": sum(r["mapped_label"] is not None for r in external.values()), "external_source_class_counts": dict(Counter(r["source_class"] for r in external.values())),
        "split_validation": split_info, "historical_candidate_rows": len(history_pairs),
        "external_lesion_or_patient_identifiers_available": False,
        "external_official_names_and_sizes_match_drive_inventory": receipts["isic_receipt"]["exact_name_and_size_match_to_drive"], "historical_drive_image_byte_identity_proven": False}
    provenance.update(official_archive_sha256=official["archive_sha256"], official_archive_url=official["archive_url"], official_metadata_byte_identity_verified=True, dataset_license="CC-BY-NC-4.0")
    return rows, ham_meta, ham_labels, splits, external, history_pairs, provenance


def freeze(args):
    *_, inputs = load_inputs(args.inputs)
    value = {"protocol": PROTOCOL, "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "freeze_scope": "Local pre-execution freeze; release follows execution", "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": source_hashes(), "inputs": inputs, "runtime": runtime(),
        "canonical_pixels": "EXIF transpose, RGB, no ICC transform or resize; dimension-bound SHA256 using HAM pixel-audit v1 domain", "dhash": "64-bit canonical RGB->L->9x8 BILINEAR left>right; radius4 includes zero and cross-prefix neighbors", "historical_dhash": "Raw decoder orientation, original bilinear definition; legacy prefix mode only for historical reconciliation", "maximum_image_pixels": 50000000, "maximum_wall_seconds": 900, "maximum_candidate_pairs": 5000000,
        "clinical_identity_adjudication": False, "training": False, "publication": "Aggregate counts and receipt hashes only; no image identifiers or raw images"}
    value["sha256"] = digest(value)
    args.freeze.parent.mkdir(parents=True, exist_ok=True)
    with args.freeze.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"frozen": True, "sha256": value["sha256"], "images": 18253}))


def decode(path):
    Image.MAX_IMAGE_PIXELS = 50000000
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as source:
            if source.width * source.height > 50000000 or getattr(source, "n_frames", 1) != 1:
                raise ValueError("Image resource bound")
            source.load()
            raw_hash = dhash(source.convert("RGB"))
            orientation = source.getexif().get(274)
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            return {"decoded_rgb_sha256": canonical_rgb_hash(rgb), "dhash": dhash(rgb), "legacy_dhash": raw_hash, "width": rgb.width, "height": rgb.height, "mode": source.mode, "orientation_transformed": orientation in {2, 3, 4, 5, 6, 7, 8}, "icc_profile_present": bool(source.info.get("icc_profile"))}


def exact_matches(left, right, field):
    lookup = defaultdict(list)
    for row in left:
        lookup[row[field]].append(row)
    for external in right:
        for ham in lookup.get(external[field], ()):
            yield ham, external


def pair_summary(pairs):
    pairs = list(pairs)
    return {"pairs": len(pairs), "unique_ham_images": len({a["sample_id"] for a, _ in pairs}), "unique_external_images": len({b["sample_id"] for _, b in pairs}), "ham_split_pair_counts": dict(Counter(a["split"] for a, _ in pairs)), "mapped_external_pairs": sum(b["mapped_label"] is not None for _, b in pairs)}


def run(args):
    rows, ham_meta, ham_labels, splits, external, history, provenance = load_inputs(args.inputs)
    frozen = json.loads(args.run.read_text())
    if frozen.get("sha256") != digest({k: v for k, v in frozen.items() if k != "sha256"}) or frozen["protocol"] != PROTOCOL or frozen["source_sha256"] != source_hashes() or frozen["inputs"] != provenance or frozen["runtime"] != runtime():
        raise ValueError("Frozen protocol, source, runtime or input changed")
    private = args.private_output.resolve()
    if private == ROOT or ROOT in private.parents:
        raise ValueError("Per-image evidence must stay outside public repository")
    private.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.public_output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc)
    if started <= datetime.fromisoformat(frozen["frozen_at_utc"]):
        raise ValueError("Execution before freeze")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("900-second cross-audit bound")))
    signal.alarm(900)
    begin = time.perf_counter()
    decoded = {"ham": [], "isic": []}
    failures = []
    for dataset, folder in (("ham", "ham_images"), ("isic", "isic_images_official")):
        with (private / (dataset + "-images.jsonl")).open("x") as stream:
            for index, expected in enumerate(rows[dataset], 1):
                sample = Path(expected["name"]).stem
                row = {"sample_id": sample, "dataset": dataset}
                if dataset == "ham":
                    row.update(split=splits[sample], lesion_id=ham_meta[sample]["lesion_id"], mapped_label=ham_labels[sample])
                else:
                    row.update(external[sample])
                path = args.inputs / folder / expected["name"]
                try:
                    if path.is_symlink() or path.stat().st_size != expected["bytes"] or sha_file(path) != expected["sha256"]:
                        raise ValueError("Encoded receipt mismatch")
                    row.update(encoded_sha256=expected["sha256"], **decode(path), status="decoded")
                    decoded[dataset].append(row)
                except TimeoutError:
                    raise
                except Exception as error:
                    row.update(status="error", error_type=type(error).__name__)
                    failures.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                if index % 2000 == 0:
                    stream.flush()
                    print(json.dumps({"dataset": dataset, "processed": index, "errors": len(failures)}), flush=True)
    ham, isic = decoded["ham"], decoded["isic"]
    exact = {}
    for field, name in (("encoded_sha256", "encoded"), ("decoded_rgb_sha256", "canonical_pixels")):
        pairs = list(exact_matches(ham, isic, field))
        exact[name] = pair_summary(pairs)
        (private / ("exact-" + name + ".json")).write_text(json.dumps([{"ham": a["sample_id"], "external": b["sample_id"], "ham_split": a["split"], "mapped_external": b["mapped_label"] is not None} for a, b in pairs], indent=2) + "\n")
    histogram, mapped_histogram, split_counts = Counter(), Counter(), Counter()
    candidate_ham, candidate_external, mapped_candidate_external = set(), set(), set()
    unresolved = mapped_unresolved = 0
    with (private / "complete-radius4.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ham_sample_id", "external_sample_id", "ham_split", "hamming_distance", "mapped_external", "encoded_equal", "canonical_pixel_equal"])
        for i, j, distance in iter_hamming_matches([int(r["dhash"], 16) for r in ham], [int(r["dhash"], 16) for r in isic], 4):
            a, b = ham[i], isic[j]
            histogram[distance] += 1
            if sum(histogram.values()) > 5000000:
                raise RuntimeError("Declared candidate bound exceeded")
            mapped = b["mapped_label"] is not None
            encoded_equal, pixel_equal = a["encoded_sha256"] == b["encoded_sha256"], a["decoded_rgb_sha256"] == b["decoded_rgb_sha256"]
            unresolved += not pixel_equal
            mapped_unresolved += mapped and not pixel_equal
            candidate_ham.add(a["sample_id"]); candidate_external.add(b["sample_id"])
            split_counts[a["split"]] += 1
            if mapped:
                mapped_histogram[distance] += 1
                mapped_candidate_external.add(b["sample_id"])
            writer.writerow([a["sample_id"], b["sample_id"], a["split"], distance, mapped, encoded_equal, pixel_equal])
    mapped_isic = [r for r in isic if r["mapped_label"] is not None]
    legacy = {(ham[i]["sample_id"], mapped_isic[j]["sample_id"], distance) for i, j, distance in iter_hamming_matches([int(r["legacy_dhash"], 16) for r in ham], [int(r["legacy_dhash"], 16) for r in mapped_isic], 4, mode="legacy_prefix")}
    reconcile = {"historical_pairs": len(history), "recomputed_legacy_pairs": len(legacy), "identical_pair_and_distance_rows": len(history & legacy), "historical_rows_not_reproduced": len(history - legacy), "new_rows_in_recomputed_legacy": len(legacy - history), "exact_historical_screen_reproduced": history == legacy}
    (private / "legacy-reconciliation.json").write_text(json.dumps({**reconcile, "historical_only": sorted(history - legacy), "recomputed_only": sorted(legacy - history)}, indent=2) + "\n")
    (private / "errors.json").write_text(json.dumps(failures, indent=2) + "\n")
    for path in private.iterdir():
        path.chmod(0o600)
    result = {"protocol": PROTOCOL, "freeze_sha256": frozen["sha256"], "status": "complete" if not failures else "incomplete_image_coverage", "started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - begin,
        "inputs": provenance, "runtime": runtime(), "decoded_counts": {k: len(v) for k, v in decoded.items()}, "error_counts": dict(Counter(r["dataset"] for r in failures)), "exact_equality": exact,
        "complete_radius_screen": {"radius": 4, "bits": 64, "zero_distance_included": True, "cross_prefix_neighbors_included": True, "all_external_candidate_pairs": sum(histogram.values()), "mapped_external_candidate_pairs": sum(mapped_histogram.values()), "all_distance_histogram": dict(sorted(histogram.items())), "mapped_distance_histogram": dict(sorted(mapped_histogram.items())), "unique_ham_images": len(candidate_ham), "unique_external_images": len(candidate_external), "unique_mapped_external_images": len(mapped_candidate_external), "ham_split_pair_counts": dict(split_counts), "all_pixel_unconfirmed_candidate_pairs": unresolved, "mapped_pixel_unconfirmed_candidate_pairs": mapped_unresolved, "completeness_scope": "Complete within the declared 64-bit Hamming radius over successfully decoded inputs; not complete for all image transformations or lesion identity"},
        "historical_reconciliation": reconcile, "orientation_transforms": {k: sum(r["orientation_transformed"] for r in v) for k, v in decoded.items()}, "icc_profiles": {k: sum(r["icc_profile_present"] for r in v) for k, v in decoded.items()},
        "external_identity_adjudication": "No external lesion/patient IDs available; perceptual candidates remain unresolved unless exact encoded/canonical pixels match. Nonmatching hashes do not establish independent patients.", "historical_metrics_changed": False, "new_model_training_or_accuracy_result": False,
        "private_artifact_sha256": {p.name: sha_file(p) for p in sorted(private.iterdir())}}
    (args.public_output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.public_output / "frozen-protocol.json").write_bytes(args.run.read_bytes())
    signal.alarm(0)
    print(json.dumps({"status": result["status"], "decoded_counts": result["decoded_counts"], "exact": exact, "all_candidates": sum(histogram.values()), "mapped_candidates": sum(mapped_histogram.values()), "historical_reconciliation": reconcile, "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", type=Path)
    action.add_argument("--run", type=Path)
    parser.add_argument("--private-output", type=Path)
    parser.add_argument("--public-output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args)
    else:
        if args.private_output is None or args.public_output is None:
            parser.error("Separate private and public outputs required")
        run(args)


if __name__ == "__main__":
    main()
