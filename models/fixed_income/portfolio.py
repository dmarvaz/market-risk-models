"""DV01 hedge sizing and empirical tail risk for a fixed-income portfolio."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from models.expected_shortfall.model import empirical_var_es_with_weights

from .pnl import full_revaluation_pnl
from .sensitivities import quote_sensitivities

Cashflows = tuple[float, float]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PortfolioLeg:
    """A position on the two-node discount curve.

    Attributes:
        cashflows: Reference cashflows at one and two years.
        multiplier: Signed scale applied to the reference position.
    """

    cashflows: Cashflows
    multiplier: float


@dataclass(frozen=True)
class PortfolioRisk:
    """Empirical risk and expected shortfall attribution for a portfolio.

    Attributes:
        var: VaR of the aggregate scenario losses.
        es: Expected shortfall of the aggregate scenario losses.
        component_es: Signed contributions in position column order.
        tail_weights: Normalized weights in original scenario row order.
    """

    var: float
    es: float
    component_es: FloatArray
    tail_weights: FloatArray


def size_parallel_dv01_hedge(
    quotes: FloatArray,
    base_leg: PortfolioLeg,
    hedge_unit_cashflows: Cashflows,
    bump_bp: float = 1.0,
) -> float:
    """Size a hedge so its parallel quote DV01 offsets the base position.

    Args:
        quotes: One- and two-year calibration quotes in decimal rates.
        base_leg: Position whose parallel DV01 is hedged.
        hedge_unit_cashflows: Hedge cashflows per unit of long notional.
        bump_bp: Sensitivity bump in basis points.

    Returns:
        Signed hedge notional, with negative values representing a short.

    Raises:
        ValueError: If the parallel DV01 per unit of hedge notional is zero.
    """
    q1, q2 = quotes
    curve_quotes = (float(q1), float(q2))
    if hedge_unit_cashflows == (0.0, 0.0):
        raise ValueError("unit hedge parallel DV01 is zero")
    unit_dv01 = quote_sensitivities(
        curve_quotes, hedge_unit_cashflows, bump_bp
    ).dv01_parallel
    if unit_dv01 == 0.0:
        raise ValueError("unit hedge parallel DV01 is zero")

    base_sensitivities = quote_sensitivities(curve_quotes, base_leg.cashflows, bump_bp)
    base_dv01 = base_leg.multiplier * base_sensitivities.dv01_parallel
    return float(-base_dv01 / unit_dv01)


def full_revaluation_pnl_by_leg(
    quotes: FloatArray,
    legs: Sequence[PortfolioLeg],
    shocks: FloatArray,
) -> FloatArray:
    """Revalue each position against the same batch of quote shocks.

    Args:
        quotes: One- and two-year calibration quotes in decimal rates.
        legs: Positions in the desired output column order.
        shocks: Decimal rate shocks with shape (n_scenarios, 2).

    Returns:
        Signed P&L with shape (n_scenarios, n_legs).

    Raises:
        ValueError: If the portfolio has no positions.
    """
    if not legs:
        raise ValueError("legs must contain at least one position")

    q1, q2 = quotes
    curve_quotes = (float(q1), float(q2))
    return np.column_stack(
        [
            leg.multiplier * full_revaluation_pnl(curve_quotes, leg.cashflows, shocks)
            for leg in legs
        ]
    )


def portfolio_var_es(pnl_by_leg: FloatArray, confidence: float) -> PortfolioRisk:
    """Measure portfolio VaR and ES and attribute ES to its positions.

    Args:
        pnl_by_leg: P&L with scenarios as rows and positions as columns.
        confidence: Loss confidence level strictly between zero and one.

    Returns:
        Portfolio risk with each ES contribution calculated using the aggregate
        loss tail weights.

    Raises:
        ValueError: If the P&L matrix is empty or invalid, the aggregate
            losses are non-finite, or the confidence level is invalid.
    """
    pnl = np.asarray(pnl_by_leg, dtype=np.float64)
    if pnl.ndim != 2 or pnl.size == 0:
        raise ValueError("pnl_by_leg must be a non-empty two-dimensional array")

    losses_by_leg = -pnl
    total_losses = losses_by_leg.sum(axis=1)
    var, es, tail_weights = empirical_var_es_with_weights(total_losses, confidence)
    component_es = np.asarray(tail_weights @ losses_by_leg, dtype=np.float64)
    return PortfolioRisk(
        var=var, es=es, component_es=component_es, tail_weights=tail_weights
    )
