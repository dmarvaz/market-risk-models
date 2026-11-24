"""Monte Carlo portfolio loss simulation with Gaussian or Student-t dependence."""

from typing import Literal

import numpy as np


def simulate_losses(
    covariance: np.ndarray,
    means: np.ndarray,
    weights: np.ndarray,
    n_sim: int = 5_000,
    copula: Literal["gaussian", "student_t"] = "gaussian",
    degrees_freedom: float = 6.0,
    seed: int = 42,
) -> np.ndarray:
    """Simulate portfolio losses.

    Args:
        covariance: Asset covariance matrix.
        means: Expected asset returns.
        weights: Portfolio weights or exposures.
        n_sim: Number of scenarios.
        copula: Elliptical dependence family.
        degrees_freedom: Student-t degrees of freedom.
        seed: Random seed.

    Returns:
        One-dimensional simulated loss distribution.
    """
    matrix = np.asarray(covariance, dtype=float)
    mean_vector = np.asarray(means, dtype=float)
    vector = np.asarray(weights, dtype=float)
    if matrix.shape != (len(vector), len(vector)) or mean_vector.shape != vector.shape:
        raise ValueError("input dimensions are inconsistent")
    if n_sim < 100:
        raise ValueError("n_sim must be at least 100")
    rng = np.random.default_rng(seed)
    if copula == "gaussian":
        scenarios = rng.multivariate_normal(mean_vector, matrix, n_sim)
    elif copula == "student_t":
        if degrees_freedom <= 2.0:
            raise ValueError("degrees_freedom must exceed two")
        scale = matrix * (degrees_freedom - 2.0) / degrees_freedom
        normal_draws = rng.multivariate_normal(np.zeros_like(vector), scale, n_sim)
        chi_draws = rng.chisquare(degrees_freedom, n_sim)
        scenarios = mean_vector + normal_draws / np.sqrt(chi_draws[:, None] / degrees_freedom)
    else:
        raise ValueError("copula must be gaussian or student_t")
    return -(scenarios @ vector)


def monte_carlo_var(
    covariance: np.ndarray,
    means: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.99,
    n_sim: int = 5_000,
    copula: Literal["gaussian", "student_t"] = "gaussian",
    degrees_freedom: float = 6.0,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Estimate VaR from simulated portfolio losses.

    Args:
        covariance: Asset covariance matrix.
        means: Expected asset returns.
        weights: Portfolio weights or exposures.
        confidence: Loss confidence level.
        n_sim: Number of scenarios.
        copula: Elliptical dependence family.
        degrees_freedom: Student-t degrees of freedom.
        seed: Random seed.

    Returns:
        Simulated losses and their VaR quantile.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")
    losses = simulate_losses(
        covariance, means, weights, n_sim, copula, degrees_freedom, seed
    )
    return {"losses": losses, "var": float(np.quantile(losses, confidence))}
