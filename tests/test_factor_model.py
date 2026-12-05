"""Verify multi-currency factor inputs, PCA, and variance attribution."""

from io import StringIO

import numpy as np

from models.fixed_income.bond import bond_cashflows, price_bond
from models.fixed_income.curve import bootstrap_curve
from models.fixed_income.factor_model import (
    bond_factor_exposures,
    correlation_pca,
    covariance_and_correlation,
    euler_variance_attribution,
    factor_changes,
    load_factor_history,
)


def test_factor_changes_use_common_dates_and_correct_units() -> None:
    """Difference aligned yields in decimals and FIX in logs."""
    treasury = StringIO(
        "date,q1,q2\n"
        "2022-01-03,0.004,0.010\n"
        "2022-01-04,0.009,0.020\n"
        "2022-01-05,0.006,0.011\n"
        "2022-01-07,0.007,0.009\n"
    )
    fx = StringIO(
        "date,fx_rate\n"
        "2022-01-07,19.0\n"
        "2022-01-03,20.0\n"
        "2022-01-06,30.0\n"
        "2022-01-05,21.0\n"
    )
    history = load_factor_history(treasury, fx)

    np.testing.assert_array_equal(
        history.dates,
        np.array(["2022-01-03", "2022-01-05", "2022-01-07"], dtype="datetime64[D]"),
    )
    np.testing.assert_allclose(
        factor_changes(history.quotes, history.fx_rates),
        [[0.002, 0.001, np.log(21.0 / 20.0)], [0.001, -0.002, np.log(19.0 / 21.0)]],
    )


def test_correlation_pca_preserves_trace_and_orthonormality() -> None:
    """Preserve the correlation spectrum and its orthonormal basis."""
    changes = np.array(
        [
            [0.001, 0.002, -0.01],
            [-0.001, -0.002, 0.00],
            [0.002, 0.003, 0.02],
            [-0.002, -0.001, -0.01],
            [0.000, 0.001, 0.01],
        ]
    )
    covariance, correlation = covariance_and_correlation(changes)
    eigenvalues, eigenvectors, explained = correlation_pca(correlation)

    np.testing.assert_allclose(covariance, np.cov(changes.T, ddof=1))
    np.testing.assert_allclose(correlation, np.corrcoef(changes.T), atol=1e-14)
    assert np.trace(correlation) == 3.0
    np.testing.assert_allclose(eigenvalues.sum(), np.trace(correlation), rtol=1e-14)
    assert np.all(np.diff(eigenvalues) <= 0.0)
    np.testing.assert_allclose(eigenvectors.T @ eigenvectors, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(
        (eigenvectors * eigenvalues) @ eigenvectors.T, correlation, atol=1e-14
    )
    np.testing.assert_allclose(explained, eigenvalues / 3.0, rtol=1e-14)


def test_euler_contributions_sum_exactly_to_quadratic_variance() -> None:
    """Allocate cross-covariances and retain negative contributions."""
    covariance = np.array([[4.0, 2.0, 1.0], [2.0, 9.0, 4.0], [1.0, 4.0, 16.0]])
    exposures = np.array([-2.0, -1.0, 4.0])

    contributions, variance = euler_variance_attribution(exposures, covariance)

    np.testing.assert_array_equal(contributions, [12.0, -3.0, 232.0])
    assert (
        float(contributions.sum())
        == variance
        == float(exposures @ covariance @ exposures)
    )


def test_bond_factor_exposures_are_signed_and_in_mxn() -> None:
    """Convert rate gradients to MXN and use MXN PV for the log FX exposure."""
    q1, q2 = 0.04, 0.045
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    spot = 20.0
    d1, d2 = bootstrap_curve(q1, q2)
    cf1, cf2 = cashflows

    exposures = bond_factor_exposures((q1, q2), cashflows, spot)

    analytic_q1 = (-cf1 + cf2 * q2 / (1.0 + q2)) * d1**2 * spot
    analytic_q2 = -cf2 * (1.0 + d1) / (1.0 + q2) ** 2 * spot
    assert np.all(exposures[:2] < 0.0)
    np.testing.assert_allclose(exposures[:2], [analytic_q1, analytic_q2], rtol=3e-8)
    assert exposures[2] == price_bond(cashflows, (d1, d2)) * spot
