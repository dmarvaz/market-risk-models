"""Tests for parametric VaR."""

import numpy as np
from scipy.stats import norm

from models.var_parametric.model import parametric_var


def test_known_variance_portfolio() -> None:
    """VaR agrees with a portfolio of known Gaussian variance."""
    covariance = np.array([[0.04, 0.0], [0.0, 0.09]])
    weights = np.array([0.5, 0.5])
    result = parametric_var(covariance, weights, confidence=0.975)
    expected = norm.ppf(0.975) * np.sqrt(0.5**2 * 0.04 + 0.5**2 * 0.09)
    assert np.isclose(result["diversified_var"], expected)
    assert result["undiversified_var"] >= result["diversified_var"]
