"""Compare a USD bond, its forward hedge, and its European put hedge in MXN."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from models.fx.fx_option import fx_option_greeks, price_fx_option

from .stress_engine import (
    _FORWARD_YEARS,
    _MXN_RATE,
    StressResult,
    StressScenario,
    evaluate_stress_scenarios,
)

_BASE_VOLATILITY = 0.12


@dataclass(frozen=True)
class OptionStressScenario(StressScenario):
    """Define simultaneous changes in USD yields, USD/MXN spot, and volatility.

    Attributes:
        name: Scenario label.
        dq1: Absolute change to the USD one-year quote in decimal rate units.
        dq2: Absolute change to the USD two-year quote in decimal rate units.
        fx_return: Simple return on USD/MXN spot, such as 0.15 for a 15% rise.
        dvol: Absolute volatility change, such as 0.05 for five percentage points.
    """

    dvol: float

    def __post_init__(self) -> None:
        """Validate the scenario shocks.

        Raises:
            ValueError: If any shock is nonfinite or the spot return is at most -100%.
        """
        super().__post_init__()
        if not isfinite(self.dvol):
            raise ValueError("volatility change must be finite")


@dataclass(frozen=True)
class OptionStressPnL:
    """Store the put's instantaneous full and Taylor P&L in MXN.

    Attributes:
        full_revaluation: Shocked put MTM minus the initial premium.
        delta_pnl: The first-order contribution from the absolute spot change.
        gamma_pnl: The second-order spot contribution.
        vega_pnl: The first-order contribution from the absolute volatility change.
        rho_usd_pnl: The first-order contribution from the USD one-year quote change.
    """

    full_revaluation: float
    delta_pnl: float
    gamma_pnl: float
    vega_pnl: float
    rho_usd_pnl: float

    @property
    def taylor(self) -> float:
        """Return the delta, gamma, raw vega, and USD rho contributions summed."""
        return self.delta_pnl + self.gamma_pnl + self.vega_pnl + self.rho_usd_pnl

    @property
    def residual(self) -> float:
        """Return the omitted terms, including vanna, volga, and rate interactions."""
        return self.full_revaluation - self.taylor


@dataclass(frozen=True)
class OptionStressResult:
    """Store P&L for the three strategies under one scenario.

    Attributes:
        scenario: Applied market shocks.
        linear: Existing stress result for the unhedged and forward-hedged bond.
        put: Full and Taylor P&L of the put leg in MXN.
    """

    scenario: OptionStressScenario
    linear: StressResult
    put: OptionStressPnL

    @property
    def bond_with_put(self) -> float:
        """Return the combined full revaluation P&L of the bond and put in MXN."""
        return self.linear.bond.full_revaluation + self.put.full_revaluation


@dataclass(frozen=True)
class OptionStressRun:
    """Store hedge terms shared by the scenarios and their P&L results.

    Attributes:
        bond_pv_usd: Base bond PV and positive USD notional of the long put.
        strike: Fixed common strike of both hedges in MXN per USD.
        maturity: Shared hedge tenor in years.
        base_volatility: Annualized base put volatility as a decimal.
        put_premium_mxn: Initial premium paid in MXN for the full put position.
        results: Scenario P&L in input order.
    """

    bond_pv_usd: float
    strike: float
    maturity: float
    base_volatility: float
    put_premium_mxn: float
    results: tuple[OptionStressResult, ...]


def evaluate_option_stress_scenarios(
    quotes: tuple[float, float],
    cashflows: tuple[float, float],
    spot: float,
    scenarios: Iterable[OptionStressScenario],
) -> OptionStressRun:
    """Stress the unhedged, forward-hedged, and put-hedged bond in MXN.

    The put buys USD downside protection with the same strike, maturity, and
    absolute notional as the forward. The USD rate follows q1, the MXN rate is
    fixed at 10%, and the base volatility is 12%. Shocks are instantaneous.

    Args:
        quotes: Base USD one- and two-year quotes as decimal rates.
        cashflows: Bond cashflows in USD at years one and two.
        spot: Base FX spot in MXN per USD.
        scenarios: Independent scenarios to apply to the same base market.

    Returns:
        Hedge terms and full revaluation of all three strategies, with Taylor
        attribution for the put leg.

    Raises:
        ValueError: If the base or shocked market levels are invalid, including
            any shock producing negative volatility.
    """
    option_scenarios = tuple(scenarios)
    linear_run = evaluate_stress_scenarios(quotes, cashflows, spot, option_scenarios)
    bond_pv_usd = -linear_run.forward_notional_usd
    strike = linear_run.forward_strike
    q1, _ = quotes
    premium = price_fx_option(
        bond_pv_usd,
        strike,
        spot,
        _MXN_RATE,
        q1,
        _BASE_VOLATILITY,
        _FORWARD_YEARS,
        "put",
    )
    greeks = fx_option_greeks(
        bond_pv_usd,
        strike,
        spot,
        _MXN_RATE,
        q1,
        _BASE_VOLATILITY,
        _FORWARD_YEARS,
        "put",
    )

    results: list[OptionStressResult] = []
    for scenario, linear in zip(option_scenarios, linear_run.results, strict=True):
        spot_change = spot * scenario.fx_return
        shocked_value = price_fx_option(
            bond_pv_usd,
            strike,
            spot * (1.0 + scenario.fx_return),
            _MXN_RATE,
            q1 + scenario.dq1,
            _BASE_VOLATILITY + scenario.dvol,
            _FORWARD_YEARS,
            "put",
        )
        put = OptionStressPnL(
            full_revaluation=shocked_value - premium,
            delta_pnl=greeks.delta * spot_change,
            gamma_pnl=0.5 * greeks.gamma * spot_change**2,
            vega_pnl=greeks.vega_raw * scenario.dvol,
            rho_usd_pnl=greeks.rho_usd * scenario.dq1,
        )
        results.append(OptionStressResult(scenario, linear, put))

    return OptionStressRun(
        bond_pv_usd, strike, _FORWARD_YEARS, _BASE_VOLATILITY, premium, tuple(results)
    )
