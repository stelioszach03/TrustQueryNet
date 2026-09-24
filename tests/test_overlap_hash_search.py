"""Exact bit-distance retrieval checks; fixtures are integers, not patient images."""

import importlib.util
from pathlib import Path
import random

import pytest

from trustquerynet.overlap_hash_search import hamming_distance, iter_hamming_matches


def brute_force(left, right, radius):
    return [
        (i, j, bin(a ^ b).count("1"))
        for j, b in enumerate(right)
        for i, a in enumerate(left)
        if bin(a ^ b).count("1") <= radius
    ]


def test_identical_hashes_are_candidates_at_radius_zero():
    assert list(iter_hamming_matches([0, 0, 3], [0], 0)) == [(0, 0, 0), (1, 0, 0)]


def test_differing_prefix_distance_one_is_retained():
    assert list(iter_hamming_matches([0], [1 << 63], 1)) == [(0, 0, 1)]


def test_legacy_mode_preserves_both_historical_omissions():
    assert list(iter_hamming_matches([0], [0, 1 << 63], 4, mode="legacy_prefix")) == []
    assert list(iter_hamming_matches([0], [1], 4, mode="legacy_prefix")) == [(0, 0, 1)]


def test_legacy_output_matches_original_prefix_loop_and_order():
    left = [0, 1, 2, 1 << 63, (1 << 63) + 3]
    right = [0, 3, 1 << 63]
    expected = [
        (i, j, bin(a ^ b).count("1"))
        for j, b in enumerate(right)
        for i, a in enumerate(left)
        if format(a, "016x")[:4] == format(b, "016x")[:4]
        and 0 < bin(a ^ b).count("1") <= 4
    ]
    assert list(iter_hamming_matches(left, right, 4, mode="legacy_prefix")) == expected


@pytest.mark.parametrize("width", [1, 7, 16, 64])
def test_complete_search_matches_brute_force_across_radii(width):
    rng = random.Random(20260924 + width)
    left = [rng.getrandbits(width) for _ in range(60)] + [0, 0, (1 << width) - 1]
    right = [rng.getrandbits(width) for _ in range(30)] + left[:12]
    for value in left[:8]:
        for flips in range(1, min(4, width) + 1):
            mask = sum(1 << bit for bit in rng.sample(range(width), flips))
            right.append(value ^ mask)
    radii = range(width + 1) if width <= 16 else (0, 1, 2, 3, 4, 5, 7, 16, 63, 64)
    for radius in radii:
        assert list(
            iter_hamming_matches(left, right, radius, bits=width)
        ) == brute_force(left, right, radius)


def test_exact_candidate_deduplication_when_many_blocks_match():
    left = [0, 1, 2, 3]
    right = [0, 3]
    observed = list(iter_hamming_matches(left, right, 4))
    assert observed == brute_force(left, right, 4)
    assert len({(i, j) for i, j, _ in observed}) == len(observed)


@pytest.mark.parametrize("left,right", [([], []), ([], [0]), ([0], [])])
def test_empty_inputs(left, right):
    assert list(iter_hamming_matches(left, right, 4)) == []


@pytest.mark.parametrize("bad", [-1, 1 << 64, True, 1.5])
def test_invalid_hashes_rejected(bad):
    with pytest.raises(ValueError):
        list(iter_hamming_matches([bad], [0], 4))


@pytest.mark.parametrize("bad", [-1, 65, True, 1.5])
def test_invalid_radius_rejected(bad):
    with pytest.raises(ValueError):
        list(iter_hamming_matches([0], [0], bad))


def test_high_bit_and_full_width_distance():
    assert hamming_distance(0, (1 << 64) - 1) == 64
    assert list(iter_hamming_matches([0], [(1 << 64) - 1], 64)) == [(0, 0, 64)]


def test_cli_defaults_are_new_version_and_legacy_is_explicit():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "overlap_cli", root / "scripts/audit_ham10000_isic2019_overlap.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = [
        "--ham-metadata-csv",
        "ham.csv",
        "--ham-image-dir",
        "ham",
        "--isic-ground-truth-csv",
        "isic.csv",
        "--isic-image-dir",
        "isic",
    ]
    parsed = module.parse_args(args)
    assert parsed.search_mode == "complete_radius"
    assert parsed.output_dir.endswith("ham10000-isic2019-radius-v2")
    assert (
        module.parse_args(args + ["--search-mode", "legacy_prefix"]).search_mode
        == "legacy_prefix"
    )


def test_output_refuses_to_overwrite_any_existing_evidence(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "overlap_cli", root / "scripts/audit_ham10000_isic2019_overlap.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "overlap_report.json").write_text("historical")
    with pytest.raises(FileExistsError):
        module.prepare_output(tmp_path)
    assert (tmp_path / "overlap_report.json").read_text() == "historical"
