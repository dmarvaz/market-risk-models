""" Vectorized full revaluation of the two-year bond. """

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bond import price_bond
from .curve import _discount_factors, bootstrap_curve


def full_revaluation_pnl(
    quotes: tuple[float, float],
    cashflows: tuple[float, float],
    shocks: ArrayLike,
) -> NDArray[np.float64]:
    """Rebootstrap and reprice the bond across all shocked quote pairs.

    Args:
        quotes: Base quotes (q1, q2) in decimal units.
        cashflows: First- and second-year cash flows in currency units.
        shocks: Array of shape (n_scenarios, 2) in (q1, q2) order.

    Returns:
        Scenario present values less the base PV, shape (n_scenarios,).

    Raises:
        ValueError: The shock shape, a curve, or a valuation is invalid.
    """
    shock_matrix = np.asarray(shocks, dtype=np.float64)
    if shock_matrix.ndim != 2 or shock_matrix.shape[1] != 2:
        raise ValueError("shocks must have shape (n_scenarios, 2)")

    base_pv = price_bond(cashflows, bootstrap_curve(*quotes))
    with np.errstate(over="ignore", invalid="ignore"):
        scenario_quotes = np.asarray(quotes, dtype=np.float64) + shock_matrix
    scenario_discounts = _discount_factors(scenario_quotes)

    with np.errstate(over="ignore", invalid="ignore"):
        pnl = scenario_discounts @ np.asarray(cashflows, dtype=np.float64) - base_pv
    if not np.isfinite(pnl).all():
        raise ValueError("scenario P&L must be finite")
    return pnl
