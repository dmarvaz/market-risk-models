# Bootstrap discount factors from annual deposit and par swap quotes.

import numpy as np
from numpy.typing import NDArray


def bootstrap_curve(q1: float, q2: float) -> tuple[float, float]:
    """Calibrate the one- and two-year discount factors.

    Args:
        q1: One-year deposit quote in decimal units.
        q2: Two-year par swap quote in decimal units with annual accrual.

    Returns:
        The discount factors (d1, d2).

    Raises:
        ValueError: A quote is non-finite or implies an invalid discount factor.
    """
    quotes = np.asarray((q1, q2), dtype=np.float64)
    if quotes.shape != (2,):
        raise ValueError("q1 and q2 must be scalars")

    d1, d2 = _discount_factors(quotes)
    return float(d1), float(d2)


def _discount_factors(quotes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calibrate one curve per quote pair along the final axis.

    Args:
        quotes: Float array with shape (..., 2) and quote order (q1, q2).

    Returns:
        Discount factors in the same shape, ordered as (d1, d2).

    Raises:
        ValueError: A quote is non-finite or a discount factor fails validation.
    """
    if not np.isfinite(quotes).all():
        raise ValueError("quotes must be finite")

    denominators = 1.0 + quotes
    if (denominators <= 0.0).any():
        raise ValueError("quotes must be greater than -1")

    with np.errstate(over="ignore", invalid="ignore"):
        d1 = 1.0 / denominators[..., 0]
        d2 = (1.0 - quotes[..., 1] * d1) / denominators[..., 1]
    discounts = np.stack((d1, d2), axis=-1)

    if not np.isfinite(discounts).all() or (discounts <= 0.0).any():
        raise ValueError("discount factors must be positive and finite")
    return discounts
