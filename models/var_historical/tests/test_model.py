"""Tests for historical VaR."""

import numpy as np
import pandas as pd

from models.var_historical.model import historical_var, rolling_historical_var


def test_historical_var_matches_full_sample_quantile() -> None:
    """Portfolio VaR equals the direct empirical loss quantile."""
    returns = pd.DataFrame({"A": [-0.04, 0.01, -0.02, 0.03], "B": [-0.01, 0.02, -0.03, 0.01]})
    weights = np.array([0.6, 0.4])
    result = historical_var(returns, weights, confidence=0.75, window=len(returns))
    expected = np.quantile(-(returns @ weights), 0.75)
    assert result["portfolio_var"] > 0.0
    assert np.isclose(result["portfolio_var"], expected)


def test_window_changes_var_and_rolling_output() -> None:
    """The configurable lookback affects the estimate."""
    returns = pd.DataFrame({"A": [-0.20, -0.15, 0.01, -0.01, 0.002, -0.003]})
    weights = np.array([1.0])
    long_var = historical_var(returns, weights, 0.95, 6)["portfolio_var"]
    short_var = historical_var(returns, weights, 0.95, 3)["portfolio_var"]
    rolling = rolling_historical_var(returns, weights, 0.95, 3)
    assert not np.isclose(long_var, short_var)
    assert rolling.notna().sum() == 4
