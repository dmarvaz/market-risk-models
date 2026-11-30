"""Correlated Gaussian shocks to the two calibration quotes."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def generate_quote_shocks(
    covariance: ArrayLike,
    n_scenarios: int,
    seed: int,
) -> NDArray[np.float64]:
    """Generate mean-zero Gaussian shocks in quote order (q1, q2).

    Args:
        covariance: Symmetric (2, 2) covariance in squared decimal units.
        n_scenarios: Number of scenarios to draw.
        seed: Seed for NumPy's default random generator.

    Returns:
        Shock matrix of shape (n_scenarios, 2) in decimal units.

    Raises:
        ValueError: The covariance, scenario count, or seed is invalid.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError("covariance must be a finite (2, 2) matrix")

    tolerance = float(np.max(np.abs(matrix))) * 1e-12
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(
        mean=np.zeros(2, dtype=np.float64),
        cov=matrix,
        size=n_scenarios,
        check_valid="raise",
        tol=tolerance,
        method="svd",
    )
