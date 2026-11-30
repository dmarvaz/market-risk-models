"""Integration checks for the synthetic two-year bond from V3."""

import numpy as np
import pytest
from pytest import approx

from models.expected_shortfall.model import empirical_var_es
from models.fixed_income import (
    QuoteSensitivities,
    bond_cashflows,
    bootstrap_curve,
    full_revaluation_pnl,
    generate_quote_shocks,
    price_bond,
    quote_sensitivities,
)
from models.taylor_var.model import taylor_pnl

_QUOTES = (0.05, 0.06)
_NOTIONAL = 1_000_000.0
_COUPON_RATE = 0.05


def test_bootstrap_and_price() -> None:
    """Match the calibration instruments and the reference present value."""
    q1, q2 = _QUOTES
    cashflows = bond_cashflows(_NOTIONAL, _COUPON_RATE)
    d1, d2 = bootstrap_curve(q1, q2)
    pv = price_bond(cashflows, (d1, d2))

    assert cashflows == (50_000.0, 1_050_000.0)
    assert d1 == approx(0.9523809523809523, rel=0, abs=1e-12)
    assert d2 == approx(0.8894878706199460, rel=0, abs=1e-12)
    assert (1 + q1) * d1 == approx(1.0, rel=0, abs=1e-12)
    assert q2 * d1 + (1 + q2) * d2 == approx(1.0, rel=0, abs=1e-12)
    assert pv == approx(981_581.31, rel=0, abs=0.005)


def test_quote_sensitivities_and_pnl() -> None:
    """Validate DV01, convexity, and P&L under common deterministic shocks."""
    cashflows = bond_cashflows(_NOTIONAL, _COUPON_RATE)
    result = quote_sensitivities(_QUOTES, cashflows, bump_bp=1.0)

    assert isinstance(result, QuoteSensitivities)
    assert result.gradient.shape == (2,)
    assert result.hessian.shape == (2, 2)
    assert result.dv01_by_quote.shape == (2,)
    assert result.dv01_by_quote == approx(
        [-0.85568819, 182.44927183], rel=0, abs=1e-6
    )
    assert result.dv01_parallel == approx(181.59358363, rel=0, abs=1e-6)
    assert result.convexity_parallel == approx(5.21747, rel=0, abs=1e-5)
    assert result.hessian[0, 1] == approx(847_615.67, rel=0, abs=0.1)
    assert result.hessian[1, 0] == result.hessian[0, 1]

    shocks = np.array(
        [[0, 0], [1, 1], [-25, 25], [100, 100]], dtype=np.float64
    ) * 1e-4
    pnl_full = full_revaluation_pnl(_QUOTES, cashflows, shocks)
    pnl_linear = taylor_pnl(shocks, result.gradient)
    pnl_quadratic = taylor_pnl(shocks, result.gradient, result.hessian)

    assert pnl_full == approx(
        [0.0, -181.567978, -4_577.240452, -17_906.474881], rel=0, abs=1e-4
    )
    assert pnl_linear == approx(
        [0.0, -181.593584, -4_582.624001, -18_159.358363], rel=0, abs=1e-4
    )
    assert pnl_quadratic == approx(
        [0.0, -181.567977, -4_577.214910, -17_903.289780], rel=0, abs=1e-4
    )


def test_full_revaluation_var_and_es() -> None:
    """Match the 99 percent reference risk on 20,000 seeded scenarios."""
    cashflows = bond_cashflows(_NOTIONAL, _COUPON_RATE)
    covariance = np.array([[4e-8, 3e-8], [3e-8, 9e-8]], dtype=np.float64)
    mc_shocks = generate_quote_shocks(covariance, n_scenarios=20_000, seed=2026)
    mc_pnl_full = full_revaluation_pnl(_QUOTES, cashflows, mc_shocks)
    var99_full, es99_full = empirical_var_es(-mc_pnl_full, confidence=0.99)

    assert mc_shocks.shape == (20_000, 2)
    assert mc_pnl_full.shape == (20_000,)
    assert var99_full == approx(1_266.96, rel=0, abs=0.005)
    assert es99_full == approx(1_433.76, rel=0, abs=0.005)


def test_empirical_var_es_at_fractional_cut() -> None:
    """Weight the VaR observation by the portion that lies in the tail."""
    losses = np.zeros(250, dtype=np.float64)
    losses[-3:] = [9.0, 11.0, 14.0]
    toy_var, toy_es = empirical_var_es(losses, confidence=0.99)

    assert toy_var == 9.0
    assert toy_es == approx(11.8, rel=0, abs=1e-10)


@pytest.mark.parametrize("invalid_quote", [np.nan, np.inf, -np.inf, -1.0, -1.01])
def test_bootstrap_rejects_invalid_quotes(invalid_quote: float) -> None:
    """Reject invalid rates in either quote position."""
    q1, q2 = _QUOTES
    with pytest.raises(ValueError):
        bootstrap_curve(invalid_quote, q2)
    with pytest.raises(ValueError):
        bootstrap_curve(q1, invalid_quote)


@pytest.mark.parametrize("q2", [1.0, 1.1])
def test_bootstrap_rejects_nonpositive_discount_factor(q2: float) -> None:
    """Reject a finite pair whose two-year discount factor is nonpositive."""
    with pytest.raises(ValueError):
        bootstrap_curve(0.0, q2)


@pytest.mark.parametrize("invalid_shock", [np.nan, np.inf, -np.inf, -2.0])
def test_full_revaluation_rejects_invalid_scenario_quotes(
    invalid_shock: float,
) -> None:
    """Validate every recalibrated curve in a batch."""
    cashflows = bond_cashflows(_NOTIONAL, _COUPON_RATE)
    shocks = np.array([[0.0, 0.0], [invalid_shock, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        full_revaluation_pnl(_QUOTES, cashflows, shocks)
