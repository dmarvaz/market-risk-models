"""Tests for VaR backtesting."""

import numpy as np

from models.backtesting.model import backtest_var, kupiec_test


def test_known_exception_rate_and_traffic_light() -> None:
    """Synthetic exceptions produce the designed rate and Basel zone."""
    losses = np.zeros(250)
    losses[[10, 60, 110, 160, 210]] = 2.0
    result = backtest_var(losses, 1.0, confidence=0.99)
    assert result["exception_count"] == 5
    assert result["traffic_light"] == "yellow"
    assert np.isclose(result["kupiec"]["exception_rate"], 0.02)


def test_kupiec_accepts_expected_failure_rate() -> None:
    """A deterministic 1% hit rate is not rejected at 5%."""
    exceptions = np.zeros(1_000, dtype=bool)
    exceptions[::100] = True
    result = kupiec_test(exceptions, 0.99)
    assert result["p_value"] > 0.05
