"""Synthetic image and counting regressions; no research inputs or network."""
import importlib.util
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("cross_pixel_audit", ROOT / "scripts/audit_cross_dataset_pixels.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_exact_comparison_retains_distinct_images_and_split_exposure():
    left = [{"sample_id": "private-a", "split": "train", "hash": "same"}, {"sample_id": "private-b", "split": "test", "hash": "same"}]
    right = [{"sample_id": "private-c", "mapped_label": "nv", "hash": "same"}, {"sample_id": "private-d", "mapped_label": None, "hash": "same"}]
    result = audit.pair_summary(audit.exact_matches(left, right, "hash"))
    assert result == {"pairs": 4, "unique_ham_images": 2, "unique_external_images": 2, "ham_split_pair_counts": {"train": 2, "test": 2}, "mapped_external_pairs": 2}
    assert "private-" not in json.dumps(result)


def test_empty_exact_result_is_zero_without_fabricated_ids():
    assert audit.pair_summary([]) == {"pairs": 0, "unique_ham_images": 0, "unique_external_images": 0, "ham_split_pair_counts": {}, "mapped_external_pairs": 0}


def test_cross_decoder_uses_same_dimension_bound_canonical_hash(tmp_path):
    image = Image.new("RGB", (3, 2), (20, 40, 80))
    exif = image.getexif()
    exif[274] = 6
    path = tmp_path / "synthetic.png"
    image.save(path, exif=exif)
    result = audit.decode(path)
    assert (result["width"], result["height"]) == (2, 3)
    assert result["orientation_transformed"]
    assert result["decoded_rgb_sha256"] == audit.canonical_rgb_hash(image.transpose(Image.Transpose.ROTATE_270))
    assert result["legacy_dhash"] == audit.dhash(image)


def test_broken_image_does_not_create_placeholder_hash(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(Exception):
        audit.decode(path)


def test_historical_class_coarsening_remains_explicit():
    assert audit.ISIC_MAP["SCC"] == audit.ISIC_MAP["AK"] == "akiec"
    assert audit.ISIC_MAP["UNK"] is None
