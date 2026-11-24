"""Tests for Expected Shortfall."""

import numpy as np

from models.expected_shortfall.model import expected_shortfall


def test_es_exceeds_var_and_is_confidence_monotone() -> None:
    """Expected Shortfall dominates VaR and grows deeper in the tail."""
    losses = np.random.default_rng(5).standard_t(df=4, size=20_000)
    low = expected_shortfall(losses, 0.95)
    high = expected_shortfall(losses, 0.99)
    assert low["expected_shortfall"] >= low["var"]
    assert high["expected_shortfall"] >= high["var"]
    assert high["expected_shortfall"] >= low["expected_shortfall"]
