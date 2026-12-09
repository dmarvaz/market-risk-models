"""Stress a two-year USD bond and a short USD/MXN forward in MXN."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from models.fixed_income.bond import price_bond
from models.fixed_income.curve import bootstrap_curve
from models.fixed_income.sensitivities import quote_sensitivities
from models.fx.fx_forward import (
    fair_forward_strike,
    fx_forward_sensitivities,
    price_fx_forward,
)

_MXN_RATE = 0.10
_FORWARD_YEARS = 1.0


@dataclass(frozen=True)
class StressScenario:
    """Define simultaneous shocks to USD yields and the USD/MXN spot.

    Attributes:
        name: Scenario label.
        dq1: Absolute shift to the USD one-year quote in decimal rate units.
        dq2: Absolute shift to the USD two-year quote in decimal rate units.
        fx_return: Simple spot return. A value of 0.15 raises spot by 15%.
    """

    name: str
    dq1: float
    dq2: float
    fx_return: float

    def __post_init__(self) -> None:
        """Validate scenario shifts.

        Raises:
            ValueError: If a shock is nonfinite or implies a nonpositive spot.
        """
        if not all(isfinite(shock) for shock in (self.dq1, self.dq2, self.fx_return)):
            raise ValueError("scenario shocks must be finite")
        if self.fx_return <= -1.0:
            raise ValueError("FX return must be greater than -100%")


@dataclass(frozen=True)
class StressPnL:
    """Store full and first-order P&L components in MXN.

    Attributes:
        full_revaluation: Shocked MTM minus base MTM.
        rates_pnl: First-order contribution of the USD quote changes.
        fx_pnl: First-order contribution of the USD/MXN spot change.
    """

    full_revaluation: float
    rates_pnl: float
    fx_pnl: float

    @property
    def taylor(self) -> float:
        """Return the first-order sum of rates and FX contributions in MXN."""
        return self.rates_pnl + self.fx_pnl

    @property
    def residual(self) -> float:
        """Return full revaluation minus first-order P&L in MXN."""
        return self.full_revaluation - self.taylor


@dataclass(frozen=True)
class StressResult:
    """Store leg-level P&L for a single scenario.

    Attributes:
        scenario: Applied market shocks.
        bond: P&L of the unhedged USD bond.
        forward: P&L of the short USD/MXN forward.
    """

    scenario: StressScenario
    bond: StressPnL
    forward: StressPnL

    @property
    def hedged(self) -> StressPnL:
        """Return the combined bond and forward P&L in MXN."""
        return StressPnL(
            self.bond.full_revaluation + self.forward.full_revaluation,
            self.bond.rates_pnl + self.forward.rates_pnl,
            self.bond.fx_pnl + self.forward.fx_pnl,
        )


@dataclass(frozen=True)
class StressRun:
    """Store hedge terms and results from a common valuation snapshot.

    Attributes:
        forward_notional_usd: Signed USD amount equal to minus the base bond PV.
        forward_strike: Strike fixed at the base at-the-money rate in MXN per USD.
        results: Scenario results in the input order.
    """

    forward_notional_usd: float
    forward_strike: float
    results: tuple[StressResult, ...]


def _bond_pv_usd(quotes: tuple[float, float], cashflows: tuple[float, float]) -> float:
    """Price the USD cashflows on the bootstrapped Treasury curve.

    Args:
        quotes: One- and two-year yields as decimal rates.
        cashflows: USD payments at years one and two.

    Returns:
        Bond PV in USD.

    Raises:
        ValueError: If the curve or price is invalid.
    """
    if not all(isfinite(quote) and quote > -1.0 for quote in quotes):
        raise ValueError("USD quotes must be finite and greater than -100%")
    return price_bond(cashflows, bootstrap_curve(*quotes))


def evaluate_stress_scenarios(
    quotes: tuple[float, float],
    cashflows: tuple[float, float],
    spot: float,
    scenarios: Iterable[StressScenario],
) -> StressRun:
    """Price the bond and its static FX hedge under each instantaneous shock.

    The one-year forward sells the base PV of the bond in USD at the base
    at-the-money strike. Its USD discount rate is q1 and its MXN rate is 10%.
    Taylor uses absolute spot changes, so the residual includes rates curvature
    and the interaction of rates with FX.

    Args:
        quotes: Base USD one- and two-year yields in decimal rate units.
        cashflows: Bond cashflows in USD at years one and two.
        spot: Base FX spot in MXN per USD.
        scenarios: Simultaneous USD yield and FX changes to apply independently.

    Returns:
        The contracted hedge terms and full and first-order P&L in MXN.

    Raises:
        ValueError: If inputs produce invalid market levels or the base bond
            PV is nonpositive.
    """
    bond_pv_usd = _bond_pv_usd(quotes, cashflows)
    if bond_pv_usd <= 0.0:
        raise ValueError("the bond must have a positive base USD PV")

    q1, q2 = quotes
    notional = -bond_pv_usd
    strike = fair_forward_strike(spot, _MXN_RATE, q1, _FORWARD_YEARS)
    base_bond_mxn = bond_pv_usd * spot
    base_forward_mxn = price_fx_forward(
        notional, strike, spot, _MXN_RATE, q1, _FORWARD_YEARS
    )
    bond_gradient = quote_sensitivities(quotes, cashflows).gradient
    bond_q1_sensitivity = spot * float(bond_gradient[0])
    bond_q2_sensitivity = spot * float(bond_gradient[1])
    forward_greeks = fx_forward_sensitivities(notional, spot, q1, _FORWARD_YEARS)

    results: list[StressResult] = []
    for scenario in scenarios:
        shocked_quotes = (q1 + scenario.dq1, q2 + scenario.dq2)
        shocked_spot = spot * (1.0 + scenario.fx_return)
        spot_change = spot * scenario.fx_return
        shocked_bond_mxn = _bond_pv_usd(shocked_quotes, cashflows) * shocked_spot
        shocked_forward_mxn = price_fx_forward(
            notional, strike, shocked_spot, _MXN_RATE, shocked_quotes[0], _FORWARD_YEARS
        )

        bond = StressPnL(
            full_revaluation=shocked_bond_mxn - base_bond_mxn,
            rates_pnl=bond_q1_sensitivity * scenario.dq1
            + bond_q2_sensitivity * scenario.dq2,
            fx_pnl=bond_pv_usd * spot_change,
        )
        forward = StressPnL(
            full_revaluation=shocked_forward_mxn - base_forward_mxn,
            rates_pnl=forward_greeks.usd_rate_sensitivity * scenario.dq1,
            fx_pnl=forward_greeks.spot_delta * spot_change,
        )
        results.append(StressResult(scenario, bond, forward))

    return StressRun(notional, strike, tuple(results))
