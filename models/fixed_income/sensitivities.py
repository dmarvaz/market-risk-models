""" Central finite differences with respect to calibration quotes. """

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .bond import price_bond
from .curve import bootstrap_curve
from .pnl import full_revaluation_pnl

_BASIS_POINT = 1e-4


@dataclass(frozen=True)
class QuoteSensitivities:
    """Price sensitivities in quote order (q1, q2).

    Attributes:
        gradient: First price derivatives in decimal quote units, shape (2,).
        hessian: Second price derivatives, shape (2, 2).
        dv01_by_quote: Negative gradient times one basis point, shape (2,).
        dv01_parallel: Sum of the two quote DV01 values.
        convexity_parallel: Sum of Hessian entries divided by the base PV.
    """

    gradient: NDArray[np.float64]
    hessian: NDArray[np.float64]
    dv01_by_quote: NDArray[np.float64]
    dv01_parallel: float
    convexity_parallel: float


def quote_sensitivities(
    quotes: tuple[float, float],
    cashflows: tuple[float, float],
    bump_bp: float = 1.0,
) -> QuoteSensitivities:
    """Estimate the gradient and Hessian by recalibrating and repricing.

    Args:
        quotes: Base quotes (q1, q2) in decimal units.
        cashflows: First- and second-year cash flows in currency units.
        bump_bp: Positive central difference step in basis points.

    Returns:
        Quote sensitivities and parallel DV01 and convexity.

    Raises:
        ValueError: The bump or a curve is invalid, or the base PV is zero.
    """
    step = float(bump_bp) * _BASIS_POINT
    step_squared = step * step
    if step <= 0.0 or step_squared == 0.0 or not np.isfinite(step_squared):
        raise ValueError("bump_bp must produce a positive, finite step and square")

    pv = price_bond(cashflows, bootstrap_curve(*quotes))
    if pv == 0.0:
        raise ValueError("parallel convexity requires a nonzero present value")

    bump_directions = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=np.float64,
    )
    changes = full_revaluation_pnl(quotes, cashflows, step * bump_directions)
    up, down = changes[:2], changes[2:4]
    gradient = (up - down) / (2.0 * step)
    diagonal = (up + down) / step_squared

    up_up, up_down, down_up, down_down = changes[4:]
    cross = (up_up - up_down - down_up + down_down) / (4.0 * step_squared)
    hessian = np.array(
        [[diagonal[0], cross], [cross, diagonal[1]]], dtype=np.float64
    )

    dv01_by_quote = -_BASIS_POINT * gradient
    return QuoteSensitivities(
        gradient=gradient,
        hessian=hessian,
        dv01_by_quote=dv01_by_quote,
        dv01_parallel=float(dv01_by_quote.sum()),
        convexity_parallel=float(hessian.sum() / pv),
    )
