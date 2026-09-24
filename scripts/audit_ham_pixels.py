#!/usr/bin/env python3
"""Frozen HAM-only integrity/pixel audit; raw records remain outside the repo."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import signal
import struct
import subprocess
import time
import warnings

from PIL import Image, ImageFile, ImageOps, __version__ as PILLOW_VERSION, features

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "trustquery-ham-input-pixels-v1"
PIXEL_DOMAIN = b"trustquery-canonical-rgb-v1\0"
PROTOCOL_DOC = ROOT / "docs/HAM_PIXEL_AUDIT_PROTOCOL_V1.md"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def metadata_records(path):
    fields, rows = read_csv(path)
    if not {"isic_id", "lesion_id"}.issubset(fields or ()):
        raise ValueError("Expected recovered ISIC-collection metadata schema")
    records = {}
    for row in rows:
        key, lesion = row["isic_id"], row["lesion_id"]
        if not key or not lesion or key in records or Path(key).name != key or "\\" in key:
            raise ValueError("Missing or duplicate metadata identity")
        records[key] = {"lesion_id": lesion}
    return fields, records


def split_records(path, metadata):
    if path is None:
        return {}, {"available": False, "reason": "No split file supplied; no split reconstructed"}
    fields, rows = read_csv(path)
    if not {"sample_id", "group_id", "split"}.issubset(fields or ()):
        raise ValueError("Persisted split schema is incomplete")
    records = {}
    for row in rows:
        key = row["sample_id"]
        if key in records or key not in metadata or row["split"] not in {"train", "val", "test"}:
            raise ValueError("Duplicate/unknown split identity or undeclared split")
        if row["group_id"] != metadata[key]["lesion_id"]:
            raise ValueError("Persisted group identity differs from recovered metadata")
        records[key] = row["split"]
    if set(records) != set(metadata):
        raise ValueError("Persisted split must cover every metadata row exactly once")
    lesions = defaultdict(set)
    for key, group in metadata.items():
        lesions[group["lesion_id"]].add(records[key])
    return records, {"available": True, "row_count": len(records),
        "split_counts": dict(sorted(Counter(records.values()).items())),
        "group_ids_match_metadata": True, "metadata_lesion_groups_spanning_splits": sum(len(v) > 1 for v in lesions.values()),
        "interpretation": "Recovered persisted split, referenced by archived configs; no original execution-time split checksum was recorded"}


def inputs(args):
    fields, metadata = metadata_records(args.metadata_csv)
    splits, split_info = split_records(args.split_csv, metadata)
    receipt = json.loads(args.extraction_receipt.read_text())
    entries = receipt.get("files", [])
    if receipt.get("status") != "complete" or len(entries) != 10015:
        raise ValueError("Complete 10015-image extraction receipt required")
    expected = {}
    for item in entries:
        name = item["name"]
        if Path(name).name != name or "\\" in name or not name.endswith(".jpg") or name in expected:
            raise ValueError("Unsafe or duplicate receipt filename")
        expected[name] = item
    if {Path(name).stem for name in expected} != set(metadata):
        raise ValueError("Metadata and extraction identities do not match")
    observed = {p.name for p in args.image_dir.iterdir()}
    if observed != set(expected) or args.image_dir.is_symlink():
        raise ValueError("Image directory must match the receipt allowlist exactly")
    for name in expected:
        p = args.image_dir / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("Image must be a regular file")
    provenance = {"image_count": len(expected), "image_inventory_sha256": digest(entries),
        "extraction_receipt_sha256": sha_file(args.extraction_receipt),
        "metadata_sha256": sha_file(args.metadata_csv),
        "split_sha256": sha_file(args.split_csv) if args.split_csv else None,
        "metadata_fields": fields, "unique_lesion_ids": len({v["lesion_id"] for v in metadata.values()}),
        "split_validation": split_info}
    return expected, metadata, splits, provenance


def runtime():
    return {"python": platform.python_version(), "pillow": PILLOW_VERSION,
        "jpeg_decoder": features.version("jpg"), "libjpeg_turbo": features.version("libjpeg_turbo"),
        "platform": platform.system(), "architecture": platform.machine()}


def source_hashes():
    return {"scripts/audit_ham_pixels.py": sha_file(Path(__file__)),
        "docs/HAM_PIXEL_AUDIT_PROTOCOL_V1.md": sha_file(PROTOCOL_DOC)}


def verify_frozen(frozen, provenance):
    unsigned = {k: v for k, v in frozen.items() if k != "sha256"}
    if digest(unsigned) != frozen.get("sha256") or frozen["protocol"] != PROTOCOL:
        raise ValueError("Frozen document hash or protocol mismatch")
    if frozen["audit_source_sha256"] != source_hashes() or frozen["inputs"] != provenance or frozen["runtime"] != runtime():
        raise ValueError("Source, input provenance or runtime changed after freeze")


def freeze(args):
    _, _, _, provenance = inputs(args)
    value = {"protocol": PROTOCOL, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_scope": "Local pre-execution freeze; public release is after the run, not public preregistration",
        "base_repository_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "audit_source_sha256": source_hashes(), "inputs": provenance, "runtime": runtime(),
        "pixel_definition": "Pillow full decode, EXIF transpose, RGB conversion; no resize or ICC color conversion; domain + big-endian width/height + RGB row-major bytes",
        "encoded_definition": "SHA256 of unchanged encoded file bytes",
        "dhash_definition": "Canonical RGB to L; resize9x8 with BILINEAR; row-major left>right bits; 64-bit value. Recorded only; no radius search or candidate adjudication",
        "resource_limits": {"maximum_pixels_per_image": 10000000, "wall_clock_seconds": 600},
        "cross_isic_measured": False, "training_performed": False}
    value["sha256"] = digest(value)
    args.freeze.parent.mkdir(parents=True, exist_ok=True)
    with args.freeze.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"frozen": True, "sha256": value["sha256"], "images": provenance["image_count"], "split_available": provenance["split_validation"]["available"]}))


def canonical_rgb_hash(rgb):
    if rgb.mode != "RGB":
        raise ValueError("Canonical hash accepts RGB only")
    header = PIXEL_DOMAIN + struct.pack(">QQ", *rgb.size)
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def dhash(rgb):
    reduced = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    values = list(reduced.tobytes())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(values[row * 9 + col] > values[row * 9 + col + 1])
    return f"{value:016x}"


def decode_record(path):
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    Image.MAX_IMAGE_PIXELS = 10000000
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Multiframe input not supported by this audit")
            if source.width * source.height > 10000000:
                raise ValueError("Image exceeds declared geometry limit")
            source.load()
            raw_geometry = list(source.size)
            mode, fmt = source.mode, source.format
            orientation = source.getexif().get(274)
            if orientation is not None and type(orientation) is not int:
                raise ValueError("Unexpected EXIF orientation representation")
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            return {"format": fmt, "original_mode": mode, "encoded_geometry": raw_geometry,
                "canonical_geometry": list(rgb.size), "exif_orientation": orientation,
                "orientation_transform_applied": orientation in {2, 3, 4, 5, 6, 7, 8},
                "icc_profile_present": bool(source.info.get("icc_profile")),
                "decoded_rgb_sha256": canonical_rgb_hash(rgb), "dhash64": dhash(rgb)}


def group_statistics(rows, field, splits_available):
    groups = defaultdict(list)
    for row in rows:
        if row.get(field):
            groups[row[field]].append(row)
    duplicates = [group for group in groups.values() if len(group) > 1]
    cross_pairs = Counter()
    cross_groups = 0
    if splits_available:
        for group in duplicates:
            counts = Counter(r["split"] for r in group)
            cross_groups += len(counts) > 1
            names = sorted(counts)
            for i, left in enumerate(names):
                for right in names[i + 1:]:
                    cross_pairs[left + "__" + right] += counts[left] * counts[right]
    aggregate = {"unique_hashes": len(groups), "equal_hash_groups": len(duplicates),
        "images_in_equal_hash_groups": sum(len(g) for g in duplicates),
        "excess_copies": sum(len(g) - 1 for g in duplicates),
        "equal_hash_pairs": sum(len(g) * (len(g) - 1) // 2 for g in duplicates),
        "groups_with_distinct_metadata_lesion_ids": sum(len({r["lesion_id"] for r in g}) > 1 for g in duplicates),
        "cross_split_groups": cross_groups if splits_available else None,
        "cross_split_pairs": dict(sorted(cross_pairs.items())) if splits_available else None}
    return aggregate, [[{k: r.get(k) for k in ("sample_id", "lesion_id", "split", field)} for r in g] for g in duplicates]


def markdown(result):
    enc, pix = result["encoded_equality"], result["canonical_pixel_equality"]
    split = result["inputs"]["split_validation"]
    lines = ["# HAM10000 input integrity and exact pixel audit", "",
        f"Audited **{result['attempted_images']} images** from the recovered HAM10000 input snapshot. Successfully decoded: **{result['decoded_images']}**. Integrity/decode errors: **{result['error_images']}**. This is a HAM-only input audit, not a new training run or cross-ISIC overlap result.", "",
        "| Equality definition | Equal-hash groups | Images in those groups | Equal pairs | Cross-split groups |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Encoded file SHA-256 | {enc['equal_hash_groups']} | {enc['images_in_equal_hash_groups']} | {enc['equal_hash_pairs']} | {enc['cross_split_groups']} |",
        f"| Canonical decoded RGB SHA-256 | {pix['equal_hash_groups']} | {pix['images_in_equal_hash_groups']} | {pix['equal_hash_pairs']} | {pix['cross_split_groups']} |", "",
        "Canonical pixels are fully decoded with Pillow, EXIF-transposed, then converted to RGB without resize or ICC color conversion. Dimensions are included in the digest. Equality means identical canonical arrays, not independent confirmation of lesion/patient identity. The historical training loader does not EXIF-transpose; orientation counts below make the distinction visible.", "",
        f"Geometry counts (canonical width×height): `{json.dumps(result['canonical_geometry_counts'], sort_keys=True)}`. Original modes: `{json.dumps(result['original_mode_counts'], sort_keys=True)}`. EXIF transforms applied: {result['orientation_transforms_applied']}. ICC profiles present: {result['icc_profile_images']}.", "",
        "## Persisted split and lesion metadata", "",
        f"Recovered metadata has {result['inputs']['unique_lesion_ids']} unique nonempty lesion IDs. Split file available: **{split['available']}**. No missing split was reconstructed.", ""]
    if split["available"]:
        lines.extend([f"Split rows: {split['row_count']}; counts: `{json.dumps(split['split_counts'], sort_keys=True)}`. Every persisted group ID matches the metadata lesion ID, and every image has one train/val/test assignment.", "",
            f"Metadata lesion groups spanning multiple splits: **{split['metadata_lesion_groups_spanning_splits']}**. Encoded cross-split equal pairs: `{json.dumps(enc['cross_split_pairs'], sort_keys=True)}`. Canonical-pixel cross-split equal pairs: `{json.dumps(pix['cross_split_pairs'], sort_keys=True)}`.", "",
            "This is the recovered persisted split referenced by the archived configuration paths. Its current hash is recorded, but the original experiments did not record an execution-time split checksum. Metadata lesion IDs do not independently establish patient identity.", ""])
    lines.extend(["## Scope and reproducibility", "",
        f"Run completed at `{result['completed_at_utc']}` in {result['elapsed_seconds']:.3f} seconds. Python {result['runtime']['python']}, Pillow {result['runtime']['pillow']}, JPEG decoder {result['runtime']['jpeg_decoder']}. Local pre-execution freeze: `{result['freeze_sha256']}`; public release occurs after execution.", "",
        "- Every receipt-listed file is retained in the attempted denominator. Encoded bytes are checked against the extraction receipt before decoding; errors are counted, not silently excluded.",
        "- Exact equality is distinct from perceptual similarity. dHash values were recorded privately, but no Hamming-radius screening or confirmation of near-duplicate candidates was performed in this audit.",
        "- ISIC image bytes are unavailable locally; no cross-dataset encoded or pixel equality, no candidate rejection, and no clean external validation is established here.",
        "- No model inference, retraining, accuracy improvement, clinical conclusion or diagnostic image assessment was performed.",
        "- Per-image hashes, geometry, errors, duplicate group members and split/lesion IDs stay private. The public artifacts contain aggregate counts and receipt hashes only, without images, raw metadata, sample IDs or Drive paths.", ""])
    return "\n".join(lines)


def run(args):
    expected, metadata, splits, provenance = inputs(args)
    frozen = json.loads(args.run.read_text())
    verify_frozen(frozen, provenance)
    private = args.private_output.resolve()
    if ROOT == private or ROOT in private.parents:
        raise ValueError("Per-image records must remain outside the public repository")
    private.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.public_output.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc)
    if started_at <= datetime.fromisoformat(frozen["frozen_at_utc"]):
        raise ValueError("Run must start after freeze")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("600-second audit limit")))
    signal.alarm(600)
    start = time.perf_counter()
    rows = []
    errors = Counter()
    with (private / "images.jsonl").open("x") as stream:
        for number, name in enumerate(sorted(expected), 1):
            sample = Path(name).stem
            row = {"sample_id": sample, "lesion_id": metadata[sample]["lesion_id"], "split": splits.get(sample), "name": name}
            p = args.image_dir / name
            try:
                if p.is_symlink() or not p.is_file():
                    raise ValueError("Image changed into a nonregular file")
                if p.stat().st_size != expected[name]["bytes"]:
                    raise ValueError("Encoded size mismatch")
                encoded = sha_file(p)
                if encoded != expected[name]["sha256"]:
                    raise ValueError("Encoded receipt hash mismatch")
                row.update(encoded_sha256=encoded, encoded_bytes=p.stat().st_size)
                row.update(decode_record(p))
                if row["format"] != "JPEG":
                    raise ValueError("Unexpected non-JPEG format")
                row["status"] = "decoded"
            except TimeoutError:
                raise
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__, error=str(exc)[:400])
                errors[type(exc).__name__] += 1
            rows.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            if number % 1000 == 0:
                stream.flush()
                print(json.dumps({"processed": number, "errors": sum(errors.values())}), flush=True)
    encoded, enc_groups = group_statistics(rows, "encoded_sha256", bool(splits))
    decoded = [r for r in rows if r["status"] == "decoded"]
    pixels, pixel_groups = group_statistics(decoded, "decoded_rgb_sha256", bool(splits))
    (private / "duplicate_groups.json").write_text(json.dumps({"encoded_equal_groups": enc_groups, "canonical_pixel_equal_groups": pixel_groups}, indent=2) + "\n")
    (private / "errors.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows if r["status"] == "error"))
    for p in private.iterdir():
        p.chmod(0o600)
    result = {"protocol": PROTOCOL, "freeze_sha256": frozen["sha256"], "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - start,
        "inputs": provenance, "runtime": runtime(), "attempted_images": len(rows), "decoded_images": len(decoded),
        "error_images": len(rows) - len(decoded), "error_type_counts": dict(errors),
        "encoded_equality": encoded, "canonical_pixel_equality": pixels,
        "canonical_geometry_counts": dict(sorted(Counter(f'{r["canonical_geometry"][0]}x{r["canonical_geometry"][1]}' for r in decoded).items())),
        "original_mode_counts": dict(Counter(r["original_mode"] for r in decoded)),
        "format_counts": dict(Counter(r["format"] for r in decoded)),
        "orientation_transforms_applied": sum(r["orientation_transform_applied"] for r in decoded),
        "icc_profile_images": sum(r["icc_profile_present"] for r in decoded),
        "dhash_computed_images": len(decoded), "dhash_radius_screen_performed": False,
        "cross_isic_measured": False, "training_performed": False,
        "private_artifact_sha256": {p.name: sha_file(p) for p in sorted(private.iterdir())}}
    (args.public_output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.public_output / "frozen-protocol.json").write_bytes(args.run.read_bytes())
    (args.public_output / "REPORT.md").write_text(markdown(result))
    signal.alarm(0)
    print(json.dumps({"status": "complete", "attempted": len(rows), "decoded": len(decoded), "errors": len(rows) - len(decoded), "encoded_equal_pairs": encoded["equal_hash_pairs"], "canonical_pixel_equal_pairs": pixels["equal_hash_pairs"], "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--extraction-receipt", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--freeze", type=Path)
    operation.add_argument("--run", type=Path)
    parser.add_argument("--private-output", type=Path)
    parser.add_argument("--public-output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args)
    else:
        if args.private_output is None or args.public_output is None:
            parser.error("Execution requires separate private and public output directories")
        run(args)


if __name__ == "__main__":
    main()
