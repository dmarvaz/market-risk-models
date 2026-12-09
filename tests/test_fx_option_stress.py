"""Verify Garman–Kohlhagen pricing, Greeks, implied vol, and FX stress P&L."""

from math import erf, exp, nextafter, sqrt

import pytest

from models.fixed_income.bond import bond_cashflows
from models.fixed_income.fx_option import (
    OptionType,
    fx_option_greeks,
    implied_volatility,
    price_fx_option,
)
from models.fixed_income.option_stress_engine import (
    OptionStressScenario,
    evaluate_option_stress_scenarios,
)
from models.fixed_income.stress_engine import evaluate_stress_scenarios

_NOTIONAL = 1_000_000.0
_SPOT = 20.7862
_STRIKE = 22.4
_MXN_RATE = 0.10
_USD_RATE = 0.0416
_QUOTES = (_USD_RATE, 0.0425)
_CASHFLOWS = bond_cashflows(_NOTIONAL, 0.05)


@pytest.mark.parametrize("strike", [18.0, 22.0, 26.0])
@pytest.mark.parametrize("r_usd", [0.0416, -0.01])
def test_put_call_parity(strike: float, r_usd: float) -> None:
    """Match the difference in MXN option values to the forward MTM."""
    sigma, maturity = 0.16, 1.5
    call = price_fx_option(
        _NOTIONAL, strike, _SPOT, _MXN_RATE, r_usd, sigma, maturity, "call"
    )
    put = price_fx_option(
        _NOTIONAL, strike, _SPOT, _MXN_RATE, r_usd, sigma, maturity, "put"
    )

    expected = _NOTIONAL * (
        _SPOT * exp(-r_usd * maturity) - strike * exp(-_MXN_RATE * maturity)
    )
    assert call - put == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("notional_usd", [_NOTIONAL, -_NOTIONAL])
def test_analytical_greeks_match_central_differences(
    option_type: OptionType, notional_usd: float
) -> None:
    """Verify spot, volatility, time, and USD rate derivatives of the signed MTM."""
    sigma, maturity = 0.15, 1.2
    h_spot, h = 0.002, 1e-5

    def value(
        *,
        spot: float = _SPOT,
        vol: float = sigma,
        r_usd: float = _USD_RATE,
        T: float = maturity,
    ) -> float:
        """Reprice the same contract at the perturbed market levels."""
        return price_fx_option(
            notional_usd, _STRIKE, spot, _MXN_RATE, r_usd, vol, T, option_type
        )

    base_pv = value()
    spot_up, spot_down = value(spot=_SPOT + h_spot), value(spot=_SPOT - h_spot)
    greeks = fx_option_greeks(
        notional_usd, _STRIKE, _SPOT, _MXN_RATE, _USD_RATE, sigma, maturity, option_type
    )
    delta = (spot_up - spot_down) / (2.0 * h_spot)
    gamma = (spot_up - 2.0 * base_pv + spot_down) / h_spot**2
    vega = (value(vol=sigma + h) - value(vol=sigma - h)) / (2.0 * h)
    rho_usd = (value(r_usd=_USD_RATE + h) - value(r_usd=_USD_RATE - h)) / (2.0 * h)
    theta = (value(T=maturity - h) - value(T=maturity + h)) / (2.0 * h * 365.0)

    assert greeks.delta == pytest.approx(delta, rel=1e-6)
    assert greeks.gamma == pytest.approx(gamma, rel=1e-6)
    assert greeks.vega_raw == pytest.approx(vega, rel=1e-8)
    assert greeks.vega_1pct == pytest.approx(vega * 0.01, rel=1e-8)
    assert greeks.theta == pytest.approx(theta, rel=1e-8)
    assert greeks.rho_usd == pytest.approx(rho_usd, rel=1e-8)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize(
    ("strike", "sigma"), [(17.5, 0.08), (22.0, 0.12), (27.0, 0.30), (20.0, 2.5)]
)
def test_implied_volatility_recovers_the_input(
    option_type: OptionType, strike: float, sigma: float
) -> None:
    """Recover known vols across moneyness and support an expanding bracket."""
    premium = price_fx_option(
        _NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, sigma, 1.0, option_type
    )

    assert implied_volatility(
        premium, _NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, 1.0, option_type
    ) == pytest.approx(sigma, rel=1e-10)


def test_implied_volatility_bisects_after_zero_vega() -> None:
    """Recover the volatility of a short OTM put from a zero-vega initial guess."""
    strike, sigma = 14.0, 0.19
    premium = price_fx_option(
        -_NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, sigma, 1.0, "put"
    )
    assert (
        fx_option_greeks(
            -_NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, 1e-6, 1.0, "put"
        ).vega_raw
        == 0.0
    )
    assert implied_volatility(
        premium,
        -_NOTIONAL,
        strike,
        _SPOT,
        _MXN_RATE,
        _USD_RATE,
        1.0,
        "put",
        initial_volatility=1e-6,
    ) == pytest.approx(sigma, rel=1e-10)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_volatility_honors_price_bounds(option_type: OptionType) -> None:
    """Map discounted intrinsic to zero volatility and reject out-of-range prices."""
    strike = 24.0
    spot_pv, strike_pv = _SPOT * exp(-_USD_RATE), strike * exp(-_MXN_RATE)
    sign = 1.0 if option_type == "call" else -1.0
    lower = _NOTIONAL * max(sign * (spot_pv - strike_pv), 0.0)
    upper = _NOTIONAL * (spot_pv if option_type == "call" else strike_pv)
    assert (
        price_fx_option(
            _NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, 0.0, 1.0, option_type
        )
        == lower
    )
    assert (
        implied_volatility(
            lower, _NOTIONAL, strike, _SPOT, _MXN_RATE, _USD_RATE, 1.0, option_type
        )
        == 0.0
    )
    for invalid in (lower - 1.0, upper, upper + 1.0):
        with pytest.raises(ValueError, match="no-arbitrage"):
            implied_volatility(
                invalid,
                _NOTIONAL,
                strike,
                _SPOT,
                _MXN_RATE,
                _USD_RATE,
                1.0,
                option_type,
            )


def test_implied_volatility_from_a_small_at_the_money_premium() -> None:
    """Preserve small positive time value at the lower price bound."""
    sigma = 1e-10
    premium = _NOTIONAL * _SPOT * erf(sigma / (2.0 * sqrt(2.0)))
    value = implied_volatility(premium, _NOTIONAL, _SPOT, _SPOT, 0.0, 0.0, 1.0, "call")

    assert value == pytest.approx(sigma, rel=1e-10, abs=0.0)


def test_implied_volatility_immediately_below_the_upper_bound() -> None:
    """Bracket a valid premium one floating-point step below the upper price."""
    notional, spot, strike = 10_000.0, 20.0, 0.31
    upper = notional * (spot * exp(-_USD_RATE))
    premium = nextafter(upper, 0.0)
    implied = implied_volatility(
        premium, notional, strike, spot, _MXN_RATE, _USD_RATE, 1.0, "call"
    )
    repriced = price_fx_option(
        notional, strike, spot, _MXN_RATE, _USD_RATE, implied, 1.0, "call"
    )

    assert implied > 1.0
    assert repriced == pytest.approx(premium, rel=1e-15)


def test_put_value_at_expiry_matches_payoff() -> None:
    """Verify that expiry uses the cash payoff with tenor zero."""
    assert (
        price_fx_option(_NOTIONAL, 22.0, 19.0, _MXN_RATE, _USD_RATE, 0.15, 0.0, "put")
        == 3_000_000.0
    )
    assert (
        price_fx_option(_NOTIONAL, 22.0, 23.0, _MXN_RATE, _USD_RATE, 0.15, 0.0, "put")
        == 0.0
    )
    with pytest.raises(ValueError, match="positive maturity"):
        implied_volatility(
            3_000_000.0, _NOTIONAL, 22.0, 19.0, _MXN_RATE, _USD_RATE, 0.0, "put"
        )


def test_put_hedge_asymmetry_and_stress_attribution() -> None:
    """Reconcile both hedge books and validate the put's asymmetric stress P&L."""
    scenarios = (
        OptionStressScenario("Risk-Off", 0.01, 0.01, 0.15, 0.05),
        OptionStressScenario("Adverse (MXN Rally + US Hike)", 0.01, 0.01, -0.15, 0.05),
        OptionStressScenario("Parallel US Hike", 0.01, 0.01, 0.0, 0.0),
    )
    linear_run = evaluate_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, scenarios)
    run = evaluate_option_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, iter(scenarios))
    risk_off, adverse, rates_only = run.results

    assert run.bond_pv_usd == -linear_run.forward_notional_usd
    assert run.strike == linear_run.forward_strike
    assert run.put_premium_mxn > 0.0
    assert adverse.linear.bond.full_revaluation < adverse.bond_with_put < 0.0
    assert risk_off.bond_with_put > max(0.0, risk_off.linear.hedged.full_revaluation)
    assert risk_off.bond_with_put < risk_off.linear.bond.full_revaluation
    assert (
        rates_only.put.delta_pnl
        == rates_only.put.gamma_pnl
        == rates_only.put.vega_pnl
        == 0.0
    )

    greeks = fx_option_greeks(
        run.bond_pv_usd, run.strike, _SPOT, _MXN_RATE, _USD_RATE, 0.12, 1.0, "put"
    )
    for scenario, result, linear in zip(
        scenarios, run.results, linear_run.results, strict=True
    ):
        put = result.put
        dS = _SPOT * scenario.fx_return
        shocked_mtm = price_fx_option(
            run.bond_pv_usd,
            run.strike,
            _SPOT + dS,
            _MXN_RATE,
            _USD_RATE + scenario.dq1,
            0.12 + scenario.dvol,
            1.0,
            "put",
        )
        assert result.scenario is scenario
        assert result.linear == linear
        assert result.bond_with_put == pytest.approx(
            linear.bond.full_revaluation + put.full_revaluation
        )
        assert put.full_revaluation == pytest.approx(shocked_mtm - run.put_premium_mxn)
        assert put.delta_pnl == pytest.approx(greeks.delta * dS)
        assert put.gamma_pnl == pytest.approx(0.5 * greeks.gamma * dS**2)
        assert put.vega_pnl == pytest.approx(greeks.vega_raw * scenario.dvol)
        assert put.rho_usd_pnl == pytest.approx(greeks.rho_usd * scenario.dq1)
        assert put.taylor + put.residual == pytest.approx(put.full_revaluation)


def test_us_two_year_shock_leaves_put_value_unchanged() -> None:
    """Apply the two-year quote shift to the bond cashflows only."""
    scenario = OptionStressScenario("US 2Y only", 0.0, 0.01, 0.0, 0.0)
    run = evaluate_option_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (scenario,))
    (result,) = run.results

    assert result.linear.bond.full_revaluation < 0.0
    assert result.put.full_revaluation == result.put.taylor == 0.0


def test_stress_rejects_negative_shocked_volatility() -> None:
    """Reject a volatility level below zero after applying an absolute shock."""
    scenario = OptionStressScenario("Vol collapse", 0.0, 0.0, 0.0, -0.13)

    with pytest.raises(ValueError, match="volatility must be finite and nonnegative"):
        evaluate_option_stress_scenarios(_QUOTES, _CASHFLOWS, _SPOT, (scenario,))
