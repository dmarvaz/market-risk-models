"""Deterministic synthetic market data shared by demonstrations and tests."""

import numpy as np
import pandas as pd


def synthetic_returns(
    n_days: int = 750,
    n_assets: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate correlated daily returns.

    Args:
        n_days: Number of business days.
        n_assets: Number of assets.
        seed: Random seed.

    Returns:
        DataFrame of correlated returns with a business-day index.
    """
    rng = np.random.default_rng(seed)
    correlation = np.full((n_assets, n_assets), 0.25)
    np.fill_diagonal(correlation, 1.0)
    volatility = np.linspace(0.008, 0.018, n_assets)
    covariance = correlation * np.outer(volatility, volatility)
    values = rng.multivariate_normal(np.zeros(n_assets), covariance, n_days)
    index = pd.bdate_range("2020-01-02", periods=n_days)
    return pd.DataFrame(values, index=index, columns=[f"Asset_{i + 1}" for i in range(n_assets)])


def stressed_returns(seed: int = 7) -> pd.DataFrame:
    """Generate low-volatility observations followed by a stress regime.

    Args:
        seed: Random seed.

    Returns:
        Two-asset daily return history.
    """
    rng = np.random.default_rng(seed)
    calm = rng.normal(0.0002, 0.007, size=(500, 2))
    stress = rng.normal(-0.001, 0.035, size=(250, 2))
    values = np.vstack([calm, stress])
    return pd.DataFrame(
        values,
        index=pd.bdate_range("2007-01-02", periods=len(values)),
        columns=["Equity", "Credit"],
    )


def dirty_prices() -> pd.DataFrame:
    """Create prices containing missing, stale, jump, and outlier observations.

    Returns:
        DataFrame designed for validation examples.
    """
    index = pd.bdate_range("2025-01-02", periods=12)
    clean = np.linspace(100.0, 102.2, len(index))
    values = np.column_stack([clean, clean * 0.8])
    frame = pd.DataFrame(values, index=index, columns=["Bond", "Equity"])
    frame.loc[index[3], "Bond"] = np.nan
    frame.loc[index[5:8], "Equity"] = frame.loc[index[4], "Equity"]
    frame.loc[index[9], "Bond"] = 160.0
    return frame
