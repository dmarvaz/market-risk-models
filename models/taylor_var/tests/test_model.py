"""Tests for Taylor VaR."""

import numpy as np

from models.taylor_var.model import delta_gamma_var, delta_normal_var
from models.var_parametric.model import parametric_var


def test_delta_normal_equals_linear_parametric_var() -> None:
    """The first-order formula equals variance-covariance VaR."""
    covariance = np.array([[0.0004, 0.0001], [0.0001, 0.0009]])
    weights = np.array([0.6, 0.4])
    taylor = delta_normal_var(weights, covariance, 0.99)
    parametric = parametric_var(covariance, weights, 0.99)["diversified_var"]
    assert np.isclose(taylor, parametric)


def test_zero_gamma_approaches_delta_normal() -> None:
    """Simulated delta-gamma VaR approaches linear VaR when Hessian is zero."""
    covariance = np.array([[0.0004]])
    linear = delta_normal_var(np.array([1.0]), covariance)
    simulated = delta_gamma_var(np.array([1.0]), np.zeros((1, 1)), covariance, n_sim=100_000)
    assert np.isclose(simulated["var"], linear, rtol=0.03)
