""" Annual cash flows and present value of a two-year fixed-rate bond. """

import numpy as np


def bond_cashflows(notional: float, coupon_rate: float) -> tuple[float, float]:
    """Build the two cash flows of an annual-pay bond.

    Args:
        notional: Principal amount in currency units.
        coupon_rate: Fixed annual coupon rate in decimal units.

    Returns:
        The first-year coupon and the second-year coupon plus principal.

    Raises:
        ValueError: A resulting cash flow is non-finite.
    """
    principal = float(notional)
    coupon = principal * float(coupon_rate)
    final_cashflow = principal + coupon
    if not np.isfinite((coupon, final_cashflow)).all():
        raise ValueError("cash flows must be finite")
    return coupon, final_cashflow


def price_bond(
    cashflows: tuple[float, float],
    discount_factors: tuple[float, float],
) -> float:
    """Discount the two annual cash flows.

    Args:
        cashflows: First- and second-year cash flows in currency units.
        discount_factors: First- and second-year discount factors.

    Returns:
        Present value in currency units.

    Raises:
        ValueError: The present value is non-finite.
    """
    cf1, cf2 = cashflows
    d1, d2 = discount_factors
    pv = float(cf1) * float(d1) + float(cf2) * float(d2)
    if not np.isfinite(pv):
        raise ValueError("present value must be finite")
    return pv
