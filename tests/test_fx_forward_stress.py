"""Verify FX forward pricing, sensitivities, and hedged stress attribution."""

from math import exp

import pytest

from models.fixed_income.bond import bond_cashflows, price_bond
from models.fixed_income.curve import bootstrap_curve
from models.fixed_income.fx_forward import (
    fair_forward_strike,
    fx_forward_sensitivities,
    price_fx_forward,
)
from models.fixed_income.stress_engine import StressScenario, evaluate_stress_scenarios

_SPOT = 20.0
_QUOTES = (0.05, 0.06)
_CASHFLOWS = bond_cashflows(1_000_000.0, 0.05)
_ADVERSE = StressScenario("Adverse (MXN Rally + US Hike)", 0.01, 0.01, -0.15)


@pytest.mark.parametrize(
    ("r_mxn", "r_usd", "maturity"),
    [(0.10, 0.05, 1.0), (0.01, -0.006, 2.5), (0.10, 0.05, 0.0)],
)
def test_atmf_forward_has_zero_mtm(r_mxn: float, r_usd: float, maturity: float) -> None:
    """Check zero initial value across rate and maturity conventions."""
    strike = fair_forward_strike(_SPOT, r_mxn, r_usd, maturity)
    mtm = price_fx_forward(-1_000_000.0, strike, _SPOT, r_mxn, r_usd, maturity)

    assert mtm == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("notional_usd", [-1_000_000.0, 1_000_000.0])
def test_forward_sensitivities_match_finite_differences(notional_usd: float) -> None:
    """Hold the contract terms fixed when bumping spot and the USD rate."""
    r_usd = 0.05
    strike, r_mxn, maturity = 21.3, 0.10, 1.25
    spot_bump, log_bump, rate_bump = 1e-4, 1e-6, 1e-6

    def value(spot: float, usd_rate: float) -> float:
        """Reprice the same contract at changed market levels."""
        return price_fx_forward(notional_usd, strike, spot, r_mxn, usd_rate, maturity)

    spot_delta = (value(_SPOT + spot_bump, r_usd) - value(_SPOT - spot_bump, r_usd)) / (
        2.0 * spot_bump
    )
    log_delta = (
        value(_SPOT * exp(log_bump), r_usd) - value(_SPOT * exp(-log_bump), r_usd)
    ) / (2.0 * log_bump)
    rate_delta = (value(_SPOT, r_usd + rate_bump) - value(_SPOT, r_usd - rate_bump)) / (
        2.0 * rate_bump
    )
    sensitivities = fx_forward_sensitivities(notional_usd, _SPOT, r_usd, maturity)

    assert sensitivities.spot_delta == pytest.approx(spot_delta, rel=1e-8)
    assert sensitivities.log_fx_exposure == pytest.approx(log_delta, rel=1e-8)
    assert sensitivities.usd_rate_sensitivity == pytest.approx(rate_delta, rel=1e-8)


def test_adverse_stress_reduces_loss_and_reconciles() -> None:
    """Verify full revaluation with the original forward strike and P&L attribution."""
    run = evaluate_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (_ADVERSE,))
    (result,) = run.results
    hedged = result.hedged

    base_pv = price_bond(_CASHFLOWS, bootstrap_curve(*_QUOTES))
    shocked_pv = price_bond(_CASHFLOWS, bootstrap_curve(0.06, 0.07))
    shocked_spot = 17.0
    expected_forward = -base_pv * (
        shocked_spot * exp(-0.06) - run.forward_strike * exp(-0.10)
    )

    assert run.forward_notional_usd == -base_pv
    assert run.forward_strike == pytest.approx(_SPOT * exp(0.10 - _QUOTES[0]))
    assert result.bond.full_revaluation == pytest.approx(
        shocked_pv * shocked_spot - base_pv * _SPOT
    )
    assert result.forward.full_revaluation == pytest.approx(expected_forward)
    assert result.bond.full_revaluation < 0.0 < result.forward.full_revaluation
    assert hedged.full_revaluation == pytest.approx(
        result.bond.full_revaluation + result.forward.full_revaluation
    )
    assert abs(hedged.full_revaluation) < 0.20 * abs(result.bond.full_revaluation)
    for pnl in (result.bond, result.forward, hedged):
        assert pnl.taylor == pytest.approx(pnl.rates_pnl + pnl.fx_pnl)
        assert pnl.taylor + pnl.residual == pytest.approx(
            pnl.full_revaluation, abs=1e-8
        )


def test_stress_residual_keeps_rates_fx_cross_terms() -> None:
    """Reconcile the additional nonlinear P&L when rates and FX move together."""
    rates_only = StressScenario("Parallel US Hike", 0.01, 0.01, 0.0)
    run = evaluate_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (rates_only, _ADVERSE))
    rates, joint = run.results
    spot_change = _SPOT * _ADVERSE.fx_return

    bond_pv_change = rates.bond.full_revaluation / _SPOT
    forward_delta_change = run.forward_notional_usd * (exp(-0.06) - exp(-0.05))
    assert joint.bond.residual - rates.bond.residual == pytest.approx(
        bond_pv_change * spot_change
    )
    assert joint.forward.residual - rates.forward.residual == pytest.approx(
        forward_delta_change * spot_change
    )


@pytest.mark.parametrize("fx_return", [-0.15, 0.15])
def test_pure_fx_shock_is_linear_in_spot(fx_return: float) -> None:
    """Check that FX shocks alone have zero residual and keep the discounted hedge."""
    scenario = StressScenario("FX only", 0.0, 0.0, fx_return)
    run = evaluate_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (scenario,))
    (result,) = run.results
    net_delta = -run.forward_notional_usd * (1.0 - exp(-_QUOTES[0]))

    for pnl in (result.bond, result.forward, result.hedged):
        assert pnl.rates_pnl == 0.0
        assert pnl.full_revaluation == pytest.approx(pnl.fx_pnl, abs=1e-8)
    assert result.hedged.full_revaluation == pytest.approx(
        net_delta * _SPOT * fx_return
    )


def test_two_year_quote_shock_leaves_forward_unchanged() -> None:
    """Check that the forward is discounted on the shocked one-year USD quote."""
    scenario = StressScenario("US 2Y only", 0.0, 0.01, 0.0)
    run = evaluate_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (scenario,))
    (result,) = run.results

    assert result.forward.full_revaluation == 0.0
    assert result.forward.taylor == 0.0
    assert result.bond.full_revaluation < 0.0
