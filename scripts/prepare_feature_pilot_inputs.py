#!/usr/bin/env python3
"""Verify/extract only the two reviewed licensed image archives on RunPod.

Input CSV/JSON receipts and weights are transferred separately over SSH. This
does not decode images, train a model, or contact any model/provider API.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import stat
import urllib.request
import zipfile

ISIC_URL = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip"
ISIC_SHA = "080a86308719d0da651ef655498fcd7c41d441a43ea98e27add2e49add498162"
HAM_SHA = "fe708ba5c8fa078da0fac82ba63d2f18e6f101914838c6a9f940895c85d372b7"


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract(archive, target, receipt, prefix, archive_sha, notices=()):
    if digest_file(archive) != archive_sha:
        raise ValueError("Archive hash differs from reviewed acquisition")
    expected = {r["name"]: r for r in receipt["files"]}
    if len(expected) != len(receipt["files"]) or any(Path(n).name != n or "\\" in n for n in expected):
        raise ValueError("Invalid expected image inventory")
    target.mkdir(mode=0o700, exist_ok=False)
    seen = set()
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            mode = member.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename or stat.S_ISLNK(mode):
                raise ValueError("Unsafe ZIP member")
            if member.is_dir():
                if member.filename != prefix + "/": raise ValueError("Unexpected ZIP directory")
                continue
            if len(path.parts) != 2 or path.parts[0] != prefix:
                raise ValueError("Unexpected ZIP path")
            name = path.name
            if name in notices:
                # Read for CRC verification; original source notices remain in the archive.
                z.read(member)
                continue
            if name not in expected or name in seen or member.file_size != expected[name]["bytes"]:
                raise ValueError("ZIP inventory differs from reviewed extraction")
            if f"{member.CRC:08x}" != str(expected[name]["zip_crc32"]).lower():
                raise ValueError("ZIP CRC differs from reviewed extraction")
            seen.add(name)
        if seen != set(expected):
            raise ValueError("Missing expected image")
        for member in members:
            name = PurePosixPath(member.filename).name
            if member.is_dir() or name not in expected: continue
            destination = target / name
            h = hashlib.sha256()
            with z.open(member) as source, destination.open("xb") as out:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(block); out.write(block)
            destination.chmod(0o600)
            if h.hexdigest() != expected[name]["sha256"]:
                raise ValueError("Image bytes differ from reviewed extraction")
    return {"images": len(seen), "bytes": sum(r["bytes"] for r in expected.values()), "archive_sha256": archive_sha, "every_image_sha256_matches_prior_receipt": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != "Linux" or not os.environ.get("RUNPOD_POD_ID"):
        raise ValueError("Input preparation is restricted to the reviewed RunPod environment")
    os.umask(0o077)
    root = args.inputs.resolve()
    archive = root / "ISIC_2019_Test_Input.official.zip"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        request = urllib.request.Request(ISIC_URL, headers={"User-Agent": "TrustQueryNetResearch/0.1"})
        size = 0
        with urllib.request.urlopen(request, timeout=60) as source, partial.open("xb") as out:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                size += len(block)
                if size > 3823247963: raise ValueError("Official archive exceeds reviewed size")
                out.write(block)
        if size != 3823247963 or digest_file(partial) != ISIC_SHA:
            raise ValueError("Official archive size/hash mismatch")
        partial.replace(archive)
    result = {}
    for dataset, filename, receipt_file, folder, prefix, expected_sha, notices in (
        ("ham", "ham-images.zip", "HAM_EXTRACTION_RECEIPT.json", "ham_images", "images", HAM_SHA, ()),
        ("isic", archive.name, "ISIC_OFFICIAL_EXTRACTION_RECEIPT.json", "isic_images_official", "ISIC_2019_Test_Input", ISIC_SHA, ("LICENSE.txt", "ATTRIBUTION.txt")),
    ):
        result[dataset] = extract(root / filename, root / folder, json.loads((root / receipt_file).read_text()), prefix, expected_sha, notices)
    result.update(completed_at_utc=datetime.now(timezone.utc).isoformat(), image_decoding=False, training=False)
    (root / "RUNPOD_INPUT_RECONSTRUCTION_RECEIPT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__": main()
