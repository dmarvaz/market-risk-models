"""Variance-covariance Value at Risk under multivariate normality."""

import numpy as np
from scipy.stats import norm


def parametric_var(
    covariance: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.99,
    portfolio_value: float = 1.0,
    means: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Calculate diversified and undiversified Gaussian VaR.

    Args:
        covariance: Asset return covariance matrix.
        weights: Portfolio weights or exposures.
        confidence: Loss confidence level.
        portfolio_value: Positive scaling value.
        means: Optional expected asset returns.

    Returns:
        Diversified VaR, undiversified VaR, and individual VaRs.
    """
    matrix = np.asarray(covariance, dtype=float)
    vector = np.asarray(weights, dtype=float)
    if matrix.shape != (len(vector), len(vector)):
        raise ValueError("covariance shape must match weights")
    if not 0.0 < confidence < 1.0 or portfolio_value <= 0.0:
        raise ValueError("invalid confidence or portfolio value")
    mean_vector = np.zeros_like(vector) if means is None else np.asarray(means, dtype=float)
    if mean_vector.shape != vector.shape:
        raise ValueError("means must match weights")
    z_score = float(norm.ppf(confidence))
    portfolio_sigma = float(np.sqrt(max(vector @ matrix @ vector, 0.0)))
    portfolio_mean = float(vector @ mean_vector)
    diversified = max(0.0, (z_score * portfolio_sigma - portfolio_mean) * portfolio_value)
    individual = (
        np.abs(vector) * (z_score * np.sqrt(np.maximum(np.diag(matrix), 0.0)) - mean_vector) * portfolio_value
    )
    return {
        "diversified_var": float(diversified),
        "undiversified_var": float(individual.sum()),
        "individual_var": individual,
    }
