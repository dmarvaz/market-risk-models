"""Tests for Black-Scholes sensitivities and P&L explain."""

import numpy as np

from models.sensitivities_pnl.model import explain_option_pnl


def test_small_move_pnl_is_well_explained() -> None:
    """Greek components and residual reconcile exactly to observed P&L."""
    result = explain_option_pnl(
        100.0,
        100.0,
        1.0,
        0.03,
        0.20,
        spot_change=0.05,
        volatility_change=0.0001,
        rate_change=0.00001,
        elapsed_time=1.0 / 252.0,
    )
    explained = sum(result[key] for key in ["delta", "gamma", "vega", "theta", "rho", "residual"])
    assert np.isclose(explained, result["total_pnl"])
    assert abs(result["residual"]) < 1e-3
