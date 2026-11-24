"""Stressed historical VaR with explicit or data-driven stress windows."""

import numpy as np
import pandas as pd


def stressed_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.99,
    window: int = 250,
    stress_start: str | pd.Timestamp | None = None,
    stress_end: str | pd.Timestamp | None = None,
) -> dict[str, float | pd.Timestamp]:
    """Compare recent VaR with VaR from a high-volatility period.

    Args:
        returns: Historical asset returns.
        weights: Portfolio weights or exposures.
        confidence: Loss confidence level.
        window: Normal and stress window length.
        stress_start: Optional inclusive stress-period start.
        stress_end: Optional inclusive stress-period end.

    Returns:
        Normal VaR, stressed VaR, and selected stress dates.
    """
    vector = np.asarray(weights, dtype=float)
    if returns.empty or returns.isna().any().any() or len(vector) != returns.shape[1]:
        raise ValueError("returns and weights are inconsistent")
    if window < 2 or window > len(returns) or not 0.0 < confidence < 1.0:
        raise ValueError("invalid window or confidence")
    portfolio_returns = returns @ vector
    normal_losses = -portfolio_returns.iloc[-window:]
    if stress_start is not None or stress_end is not None:
        if stress_start is None or stress_end is None:
            raise ValueError("both stress dates are required")
        stress = portfolio_returns.loc[pd.Timestamp(stress_start) : pd.Timestamp(stress_end)]
        if len(stress) < 2:
            raise ValueError("stress period is too short")
    else:
        rolling_volatility = portfolio_returns.rolling(window).std(ddof=1)
        stress_end_index = rolling_volatility.idxmax()
        end_location = returns.index.get_loc(stress_end_index)
        stress = portfolio_returns.iloc[end_location - window + 1 : end_location + 1]
    return {
        "normal_var": float(np.quantile(-normal_losses * -1.0, confidence)),
        "stressed_var": float(np.quantile(-stress, confidence)),
        "stress_start": pd.Timestamp(stress.index[0]),
        "stress_end": pd.Timestamp(stress.index[-1]),
    }
