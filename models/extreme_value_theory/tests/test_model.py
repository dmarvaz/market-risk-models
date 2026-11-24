"""Tests for Extreme Value Theory."""

import numpy as np

from models.extreme_value_theory.model import fit_gev, hill_estimator, pot_risk


def test_heavy_tailed_pot_risk_and_hill_estimate() -> None:
    """Student-t losses produce positive tail estimates and coherent risk."""
    rng = np.random.default_rng(11)
    losses = np.abs(rng.standard_t(df=3, size=10_000))
    result = pot_risk(losses, confidence=0.999, threshold_quantile=0.95)
    hill = hill_estimator(losses, 300)
    assert result["var"] > result["threshold"]
    assert result["expected_shortfall"] >= result["var"]
    assert 0.1 < hill < 0.8


def test_gev_mle_returns_valid_scale() -> None:
    """Block-maxima MLE returns finite parameters and positive scale."""
    losses = np.abs(np.random.default_rng(4).standard_t(df=4, size=4_000))
    result = fit_gev(losses, block_size=20)
    assert result["scale"] > 0.0
    assert np.isfinite(result["shape"])
