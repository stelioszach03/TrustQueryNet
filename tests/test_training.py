import numpy as np

from trustquerynet.training.trainer import _build_weighted_sample_weights

import pytest


def test_mc_calibration_basis_uses_aligned_predictive_mean():
    from trustquerynet.training.trainer import _prediction_basis
    reference = {"indices": np.array([10, 20]), "labels": np.array([0, 1]),
        "logits": np.array([[9., 0.], [0., 9.]]), "probs": np.array([[0.999, 0.001], [0.001, 0.999]])}
    mc = {"indices": np.array([20, 10]), "labels": np.array([1, 0]), "mean_probs": np.array([[0.3, 0.7], [0.8, 0.2]])}
    logits, probs, basis = _prediction_basis(reference, mc)
    np.testing.assert_allclose(probs, [[0.8, 0.2], [0.3, 0.7]])
    np.testing.assert_allclose(np.exp(logits), probs)
    assert basis == "log_mc_mean_probabilities"
    unchanged = _prediction_basis(reference, None)
    np.testing.assert_array_equal(unchanged[0], reference["logits"])
    assert unchanged[2] == "deterministic_logits"


def test_mc_calibration_basis_rejects_changed_ids_or_labels():
    from trustquerynet.training.trainer import _prediction_basis
    reference = {"indices": np.array([10]), "labels": np.array([0])}
    for mc in ({"indices": np.array([11]), "labels": np.array([0]), "mean_probs": np.array([[0.8, 0.2]])},
               {"indices": np.array([10]), "labels": np.array([1]), "mean_probs": np.array([[0.8, 0.2]])}):
        with pytest.raises(ValueError):
            _prediction_basis(reference, mc)


def test_build_weighted_sample_weights_is_inverse_frequency():
    labels = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
    weights = _build_weighted_sample_weights(labels)

    expected = np.array([1 / 3, 1 / 3, 1 / 3, 1 / 1, 1 / 2, 1 / 2], dtype=np.float64)
    np.testing.assert_allclose(weights, expected)
