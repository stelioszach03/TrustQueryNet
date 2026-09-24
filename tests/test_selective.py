import numpy as np
import pandas as pd
import pytest

from trustquerynet.eval.selective import aurc_from_curve, risk_coverage_curve


def test_risk_coverage_coverage_is_monotonic():
    probs = np.array(
        [
            [0.95, 0.05],
            [0.70, 0.30],
            [0.55, 0.45],
            [0.51, 0.49],
        ]
    )
    y_true = np.array([0, 0, 1, 1])
    curve = risk_coverage_curve(y_true, probs, thresholds=[0.0, 0.5, 0.7, 0.9])
    assert curve["coverage"].is_monotonic_decreasing


def test_aurc_is_non_negative_for_valid_curve():
    probs = np.array(
        [
            [0.95, 0.05],
            [0.70, 0.30],
            [0.55, 0.45],
            [0.51, 0.49],
        ]
    )
    y_true = np.array([0, 0, 1, 1])
    curve = risk_coverage_curve(y_true, probs, thresholds=np.linspace(0.0, 1.0, 11))
    assert aurc_from_curve(curve) >= 0.0


def test_aurc_supports_numpy_1_and_2_without_version_specific_function(monkeypatch):
    monkeypatch.delattr(np, "trapezoid", raising=False)
    curve = pd.DataFrame({"coverage": [0, .5, 1], "selective_risk": [0, .2, .4]})
    assert aurc_from_curve(curve) == pytest.approx(.2)
