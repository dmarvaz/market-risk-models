"""Non-parametric historical Value at Risk calculations."""

import numpy as np
import pandas as pd


def _validate_inputs(returns: pd.DataFrame, weights: np.ndarray, confidence: float) -> None:
    """Validate common historical VaR inputs.

    Args:
        returns: Asset return observations.
        weights: Portfolio weights.
        confidence: Quantile confidence level.

    Raises:
        ValueError: If an input is inconsistent.
    """
    if returns.empty or returns.isna().any().any():
        raise ValueError("returns must be non-empty and complete")
    if len(weights) != returns.shape[1]:
        raise ValueError("weights must match the number of assets")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")


def historical_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.99,
    window: int = 250,
) -> dict[str, float | pd.Series]:
    """Calculate portfolio and stand-alone historical VaR.

    Args:
        returns: Rows of historical asset returns.
        weights: Currency exposures or normalized portfolio weights.
        confidence: Loss confidence level.
        window: Number of most recent observations to use.

    Returns:
        Portfolio VaR, asset VaR, and scenario contributions.
    """
    vector = np.asarray(weights, dtype=float)
    _validate_inputs(returns, vector, confidence)
    if window < 2:
        raise ValueError("window must contain at least two observations")
    sample = returns.iloc[-min(window, len(returns)) :]
    asset_losses = -sample.mul(vector, axis=1)
    portfolio_losses = asset_losses.sum(axis=1)
    value = float(np.quantile(portfolio_losses, confidence))
    scenario_position = int(np.argmin(np.abs(portfolio_losses.to_numpy() - value)))
    contribution = asset_losses.iloc[scenario_position].rename("contribution")
    asset_var = asset_losses.quantile(confidence).rename("asset_var")
    return {"portfolio_var": value, "asset_var": asset_var, "contribution": contribution}


def rolling_historical_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.99,
    window: int = 250,
) -> pd.Series:
    """Calculate a rolling historical portfolio VaR series.

    Args:
        returns: Rows of historical asset returns.
        weights: Portfolio weights.
        confidence: Loss confidence level.
        window: Rolling lookback length.

    Returns:
        Rolling VaR indexed like ``returns``.
    """
    vector = np.asarray(weights, dtype=float)
    _validate_inputs(returns, vector, confidence)
    if window < 2 or window > len(returns):
        raise ValueError("window must be between two and the sample length")
    losses = -(returns @ vector)
    return losses.rolling(window).quantile(confidence).rename("historical_var")
