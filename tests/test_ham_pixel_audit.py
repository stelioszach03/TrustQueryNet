"""Synthetic-array/metadata checks; these do not inspect research image data."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

source = Path(__file__).resolve().parents[1] / "scripts/audit_ham_pixels.py"
spec = importlib.util.spec_from_file_location("ham_pixel_audit", source)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PixelAuditTests(unittest.TestCase):
    def test_identical_pixels_different_encoding_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.png", Path(directory) / "b.png"
            image = Image.new("RGB", (9, 8), (20, 40, 60))
            image.save(first, compress_level=0)
            info = PngImagePlugin.PngInfo()
            info.add_text("synthetic-test", "different metadata")
            image.save(second, pnginfo=info, compress_level=9)
            self.assertNotEqual(audit.sha_file(first), audit.sha_file(second))
            self.assertEqual(audit.decode_record(first)["decoded_rgb_sha256"], audit.decode_record(second)["decoded_rgb_sha256"])

    def test_geometry_is_part_of_canonical_digest(self):
        left, right = Image.new("RGB", (2, 3)), Image.new("RGB", (3, 2))
        self.assertEqual(left.tobytes(), right.tobytes())
        self.assertNotEqual(audit.canonical_rgb_hash(left), audit.canonical_rgb_hash(right))

    def test_exif_orientation_is_applied(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "oriented.png"
            image = Image.new("RGB", (3, 2))
            image.putdata([(i * 30, 0, 0) for i in range(6)])
            exif = image.getexif()
            exif[274] = 6
            image.save(p, exif=exif)
            row = audit.decode_record(p)
            self.assertEqual(row["canonical_geometry"], [2, 3])
            self.assertTrue(row["orientation_transform_applied"])
            self.assertEqual(row["decoded_rgb_sha256"], audit.canonical_rgb_hash(image.transpose(Image.Transpose.ROTATE_270)))

    def test_corrupt_file_raises_instead_of_fabricating_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "broken.jpg"
            p.write_bytes(b"not an image")
            with self.assertRaises(Exception):
                audit.decode_record(p)

    def test_dhash_is_64_bits_and_not_pixel_identity(self):
        one, two = Image.new("RGB", (9, 8), (0, 0, 0)), Image.new("RGB", (9, 8), (255, 255, 255))
        self.assertNotEqual(audit.canonical_rgb_hash(one), audit.canonical_rgb_hash(two))
        self.assertEqual(audit.dhash(one), audit.dhash(two))
        self.assertEqual(len(audit.dhash(one)), 16)

    def test_exact_group_and_cross_split_counts(self):
        rows = [{"sample_id": "a", "lesion_id": "l1", "split": "train", "hash": "x"},
                {"sample_id": "b", "lesion_id": "l1", "split": "train", "hash": "x"},
                {"sample_id": "c", "lesion_id": "l2", "split": "test", "hash": "x"},
                {"sample_id": "d", "lesion_id": "l3", "split": "val", "hash": "y"}]
        result, _ = audit.group_statistics(rows, "hash", True)
        self.assertEqual(result["equal_hash_pairs"], 3)
        self.assertEqual(result["cross_split_pairs"], {"test__train": 2})
        self.assertEqual(result["groups_with_distinct_metadata_lesion_ids"], 1)
        self.assertIsNone(audit.group_statistics(rows, "hash", False)[0]["cross_split_groups"])

    def test_split_requires_unique_complete_consistent_metadata(self):
        metadata = {"a": {"lesion_id": "l1"}, "b": {"lesion_id": "l2"}}
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "split.csv"
            cases = ["sample_id,group_id,split\na,l1,train\na,l1,test\n", "sample_id,group_id,split\na,l1,train\n", "sample_id,group_id,split\na,l1,train\nb,WRONG,test\n"]
            for text in cases:
                p.write_text(text)
                with self.assertRaises(ValueError):
                    audit.split_records(p, metadata)
            p.write_text("sample_id,group_id,split\na,l1,train\nb,l2,test\n")
            self.assertEqual(audit.split_records(p, metadata)[0], {"a": "train", "b": "test"})

    def test_absent_split_is_not_inferred(self):
        split, information = audit.split_records(None, {"a": {"lesion_id": "l1"}})
        self.assertEqual(split, {})
        self.assertFalse(information["available"])

    def test_freeze_rejects_input_or_document_change(self):
        provenance = {"input_hash": "abc"}
        frozen = {"protocol": audit.PROTOCOL, "audit_source_sha256": audit.source_hashes(), "inputs": provenance, "runtime": audit.runtime()}
        frozen["sha256"] = audit.digest(frozen)
        audit.verify_frozen(frozen, provenance)
        with self.assertRaisesRegex(ValueError, "changed after freeze"):
            audit.verify_frozen(frozen, {"input_hash": "changed"})
        bad = copy.deepcopy(frozen)
        bad["inputs"]["input_hash"] = "changed"
        with self.assertRaisesRegex(ValueError, "hash or protocol"):
            audit.verify_frozen(bad, provenance)


if __name__ == "__main__":
    unittest.main()
