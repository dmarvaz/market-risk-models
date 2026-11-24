"""Taylor-approximated and full-revaluation Value at Risk."""

from collections.abc import Callable

import numpy as np
from scipy.stats import norm


def delta_normal_var(
    delta: np.ndarray,
    covariance: np.ndarray,
    confidence: float = 0.99,
) -> float:
    """Calculate delta-normal VaR.

    Args:
        delta: First-order portfolio gradient.
        covariance: Risk-factor covariance matrix.
        confidence: Loss confidence level.

    Returns:
        Delta-normal VaR.
    """
    gradient = np.asarray(delta, dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    if matrix.shape != (len(gradient), len(gradient)):
        raise ValueError("covariance shape must match delta")
    return float(norm.ppf(confidence) * np.sqrt(max(gradient @ matrix @ gradient, 0.0)))


def delta_gamma_var(
    delta: np.ndarray,
    gamma: np.ndarray,
    covariance: np.ndarray,
    confidence: float = 0.99,
    n_sim: int = 50_000,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Estimate delta-gamma VaR by simulating risk-factor changes.

    Args:
        delta: First-order portfolio gradient.
        gamma: Symmetric Hessian matrix.
        covariance: Risk-factor covariance matrix.
        confidence: Loss confidence level.
        n_sim: Number of scenarios.
        seed: Random seed.

    Returns:
        Delta-gamma losses and VaR.
    """
    gradient = np.asarray(delta, dtype=float)
    hessian = np.asarray(gamma, dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    expected_shape = (len(gradient), len(gradient))
    if hessian.shape != expected_shape or matrix.shape != expected_shape:
        raise ValueError("gamma and covariance must match delta")
    rng = np.random.default_rng(seed)
    shocks = rng.multivariate_normal(np.zeros(len(gradient)), matrix, n_sim)
    pnl = shocks @ gradient + 0.5 * np.einsum("bi,ij,bj->b", shocks, hessian, shocks)
    losses = -pnl
    return {"losses": losses, "var": float(np.quantile(losses, confidence))}


def full_revaluation_var(
    initial_value: float,
    pricer: Callable[[np.ndarray], np.ndarray],
    covariance: np.ndarray,
    confidence: float = 0.99,
    n_sim: int = 50_000,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Calculate VaR using a vectorized full-revaluation function.

    Args:
        initial_value: Portfolio value before shocks.
        pricer: Function mapping an ``(n_sim, n_factors)`` shock array to values.
        covariance: Risk-factor covariance matrix.
        confidence: Loss confidence level.
        n_sim: Number of scenarios.
        seed: Random seed.

    Returns:
        Full-revaluation losses and VaR.
    """
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    rng = np.random.default_rng(seed)
    shocks = rng.multivariate_normal(np.zeros(matrix.shape[0]), matrix, n_sim)
    values = np.asarray(pricer(shocks), dtype=float).reshape(-1)
    if len(values) != n_sim:
        raise ValueError("pricer must return one value per scenario")
    losses = initial_value - values
    return {"losses": losses, "var": float(np.quantile(losses, confidence))}
