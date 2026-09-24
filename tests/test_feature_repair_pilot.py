"""Synthetic contract checks only; no medical data or real-data pilot execution."""
import copy
import importlib.util
from pathlib import Path
import sys
import hashlib
import json
import zipfile

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("feature_repair_pilot", SCRIPTS / "run_feature_repair_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
prep_spec = importlib.util.spec_from_file_location("feature_pilot_inputs", SCRIPTS / "prepare_feature_pilot_inputs.py")
prep = importlib.util.module_from_spec(prep_spec)
prep_spec.loader.exec_module(prep)


def test_random_and_bald_acquisition_has_no_oracle_input():
    samples = np.array([[[.9, .1], [.5, .5], [.9, .1]], [[.1, .9], [.5, .5], [.1, .9]]])
    assert pilot.acquire("bald", sample_probabilities=samples, budget=2, seed=17).tolist() == [0, 2]
    for method in ("random", "bald"):
        selected = pilot.acquire(method, sample_probabilities=samples, budget=2, seed=17)
        assert len(np.unique(selected)) == 2
        with pytest.raises(TypeError):
            pilot.acquire(method, sample_probabilities=samples, budget=2, seed=17, clean_labels=[0, 1, 0])
    with pytest.raises(ValueError, match="stochastic"):
        pilot.acquire("bald", sample_probabilities=np.ones((2, 3, 2)) / 2, budget=1, seed=17)


def test_oracle_changes_only_selected_labels():
    observed = np.array([0, 1, 2, 0])
    clean = np.array([2, 0, 1, 2])
    repaired = pilot.oracle_repair(observed, [1, 3], clean)
    assert repaired.tolist() == [0, 0, 2, 2]
    assert observed.tolist() == [0, 1, 2, 0]
    for invalid in ([1, 1], [-1], [4]):
        with pytest.raises(ValueError):
            pilot.oracle_repair(observed, invalid, clean)


def test_matched_optimizer_and_rng_continuation_is_identical_for_same_labels():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    head = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(3, 2))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    features = np.random.default_rng(3).normal(size=(12, 3)).astype(np.float32)
    labels = np.arange(12) % 2
    pilot.train_head(head, optimizer, features, labels, np.ones(2), 1, 2000)
    results = []
    for _ in range(2):
        arm = copy.deepcopy(head)
        opt = torch.optim.AdamW(arm.parameters(), lr=.001, weight_decay=.0001)
        opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        losses = pilot.train_head(arm, opt, features, labels, np.ones(2), 1, 5000)
        results.append((pilot.state_hash(arm), losses))
    assert results[0] == results[1]


def test_external_sensitivity_reuses_exact_mc_draws():
    base = {"logits": np.arange(21).reshape(3, 7), "probs": np.ones((3, 7)) / 7, "indices": np.arange(3), "labels": np.array([0, 1, 2])}
    mc = {"indices": np.arange(3), "labels": base["labels"], "mean_probs": base["probs"], "samples": np.arange(42).reshape(2, 3, 7), "mechanism": {"sample_count": 2}}
    sliced, sampled = pilot.slice_predictions(base, mc, [0, 2])
    np.testing.assert_array_equal(sampled["samples"], mc["samples"][:, [0, 2]])
    np.testing.assert_array_equal(sliced["indices"], [0, 2])
    np.testing.assert_array_equal(sampled["indices"], sliced["indices"])


def test_metrics_include_all_classes_and_explicit_unavailable_values():
    labels = np.array([0, 1, 0, 1])
    probabilities = np.full((4, 7), .02)
    probabilities[np.arange(4), labels] = .88
    result = pilot.metric_bundle(labels, probabilities)
    assert result["balanced_accuracy"] == 1
    assert result["nll"] == pytest.approx(-np.log(.88))
    assert len(result["per_class"]) == 7
    assert result["per_class"]["bkl"]["support"] == 0
    assert "unavailable_metric_reasons" in result
    abstained = pilot.metric_bundle(labels, np.full((4, 7), 1/7))
    assert abstained["coverage_at_0.5"] == 0
    assert abstained["risk_at_0.5"] is None
    assert "risk_at_0.5" in abstained["unavailable_metric_reasons"]


def test_runpod_guard_prevents_laptop_real_data_execution(monkeypatch):
    monkeypatch.setattr(pilot.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("RUNPOD_POD_ID", "synthetic")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="local/MPS fallback"):
        pilot.require_runpod_cuda()


def test_archive_reconstruction_checks_actual_bytes_and_rejects_traversal(tmp_path):
    payload = b"synthetic-not-an-image"
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("images/synthetic.jpg", payload)
    with zipfile.ZipFile(archive) as z:
        crc = f"{z.infolist()[0].CRC:08x}"
    receipt = {"files": [{"name": "synthetic.jpg", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "zip_crc32": crc}]}
    result = prep.extract(archive, tmp_path / "safe", receipt, "images", prep.digest_file(archive))
    assert result["images"] == 1
    assert (tmp_path / "safe/synthetic.jpg").read_bytes() == payload
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr("../escape", b"bad")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        prep.extract(archive, tmp_path / "unsafe", receipt, "images", prep.digest_file(archive))
    assert not (tmp_path / "escape").exists()
