"""Euler Component VaR and leave-one-position-out Incremental VaR."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def incremental_component_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.99,
) -> dict[str, float | pd.DataFrame]:
    """Calculate Gaussian portfolio, component, and incremental VaR.

    Args:
        returns: Historical asset returns used to estimate covariance.
        weights: Portfolio weights or exposures.
        confidence: Loss confidence level.

    Returns:
        Total VaR and an asset-level contribution table.
    """
    vector = np.asarray(weights, dtype=float)
    if returns.empty or returns.isna().any().any() or len(vector) != returns.shape[1]:
        raise ValueError("returns and weights are inconsistent")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")
    covariance = returns.cov().to_numpy()
    z_score = float(norm.ppf(confidence))
    variance = float(vector @ covariance @ vector)
    sigma = float(np.sqrt(max(variance, 0.0)))
    if sigma == 0.0:
        raise ValueError("portfolio volatility must be positive")
    total_var = z_score * sigma
    marginal = z_score * (covariance @ vector) / sigma
    component = vector * marginal
    incremental = np.empty_like(vector)
    for index in range(len(vector)):
        reduced = vector.copy()
        reduced[index] = 0.0
        reduced_var = z_score * np.sqrt(max(float(reduced @ covariance @ reduced), 0.0))
        incremental[index] = total_var - reduced_var
    table = pd.DataFrame(
        {
            "weight": vector,
            "marginal_var": marginal,
            "component_var": component,
            "incremental_var": incremental,
        },
        index=returns.columns,
    )
    return {"portfolio_var": total_var, "contributions": table}
