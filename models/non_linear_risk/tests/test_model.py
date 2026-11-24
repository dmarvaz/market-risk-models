"""Tests for non-linear option risk."""

from models.non_linear_risk.model import compare_option_var


def test_full_option_losses_are_non_normal() -> None:
    """Full option revaluation rejects Gaussianity under material curvature."""
    result = compare_option_var(100.0, 100.0, 0.5, 0.02, 0.45, n_sim=40_000)
    diagnostics = result["diagnostics"]
    assert diagnostics["jarque_bera_p_value"] < 0.01
    assert abs(diagnostics["skewness"]) > 0.05
    assert result["var"]["monte_carlo"] > 0.0
