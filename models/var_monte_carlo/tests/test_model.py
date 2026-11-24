"""Tests for Monte Carlo VaR."""

import numpy as np
from scipy.stats import norm

from models.var_monte_carlo.model import monte_carlo_var


def test_more_simulations_converge_to_gaussian_var() -> None:
    """A large simulation is close to the analytical Gaussian quantile."""
    covariance = np.array([[0.0004]])
    means = np.array([0.0])
    weights = np.array([1.0])
    small = monte_carlo_var(covariance, means, weights, 0.99, 1_000, seed=9)
    large = monte_carlo_var(covariance, means, weights, 0.99, 100_000, seed=9)
    analytical = norm.ppf(0.99) * 0.02
    assert abs(large["var"] - analytical) < 0.001
    assert abs(large["var"] - analytical) < abs(small["var"] - analytical)


def test_student_t_produces_finite_losses() -> None:
    """Student-t dependence produces a usable loss distribution."""
    result = monte_carlo_var(
        np.eye(2) * 0.0001,
        np.zeros(2),
        np.array([0.5, 0.5]),
        copula="student_t",
        n_sim=2_000,
    )
    assert np.isfinite(result["losses"]).all()
    assert result["var"] > 0.0
