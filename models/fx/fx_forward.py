"""Price and differentiate a USD/MXN forward with continuous discounting."""

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class FXForwardSensitivities:
    """Store the forward's signed first-order MXN sensitivities.

    Attributes:
        spot_delta: dV/dS, in MXN per unit change in MXN per USD.
        log_fx_exposure: S * dV/dS, in MXN per unit of log USD/MXN return.
        usd_rate_sensitivity: dV/dr_usd, in MXN per unit of decimal USD rate.
    """

    spot_delta: float
    log_fx_exposure: float
    usd_rate_sensitivity: float


def _discount_factor(rate: float, maturity: float) -> float:
    """Discount a continuous rate over a nonnegative maturity.

    Args:
        rate: Annual continuously compounded rate as a decimal.
        maturity: Time to settlement in years.

    Returns:
        The discount factor exp(-rate * maturity).

    Raises:
        ValueError: If the rate or maturity is invalid.
    """
    if not isfinite(rate) or not isfinite(maturity) or maturity < 0.0:
        raise ValueError(
            "rate must be finite and maturity must be finite and nonnegative"
        )
    return exp(-rate * maturity)


def fair_forward_strike(spot: float, r_mxn: float, r_usd: float, T: float) -> float:
    """Compute the at-the-money forward strike with zero initial MTM.

    Args:
        spot: Spot in MXN per USD.
        r_mxn: Annual continuously compounded MXN rate as a decimal.
        r_usd: Annual continuously compounded USD rate as a decimal.
        T: Time to settlement in years.

    Returns:
        The fair strike in MXN per USD.

    Raises:
        ValueError: If spot, either rate, or maturity is invalid.
    """
    if not isfinite(spot) or spot <= 0.0:
        raise ValueError("spot must be finite and positive")
    return spot * _discount_factor(r_usd - r_mxn, T)


def price_fx_forward(
    notional_usd: float,
    strike: float,
    spot: float,
    r_mxn: float,
    r_usd: float,
    T: float,
) -> float:
    """Mark a USD/MXN forward to market in MXN.

    Args:
        notional_usd: Signed USD principal. A negative amount sells USD.
        strike: Contracted settlement rate in MXN per USD.
        spot: Current spot in MXN per USD.
        r_mxn: Annual continuously compounded MXN rate as a decimal.
        r_usd: Annual continuously compounded USD rate as a decimal.
        T: Time to settlement in years.

    Returns:
        The signed present value in MXN.

    Raises:
        ValueError: If notional, strike, spot, rates, or maturity are invalid.
    """
    if not isfinite(notional_usd):
        raise ValueError("notional must be finite")
    if not isfinite(strike) or strike <= 0.0 or not isfinite(spot) or spot <= 0.0:
        raise ValueError("strike and spot must be finite and positive")

    discounted_spot = spot * _discount_factor(r_usd, T)
    discounted_strike = strike * _discount_factor(r_mxn, T)
    return notional_usd * (discounted_spot - discounted_strike)


def fx_forward_sensitivities(
    notional_usd: float, spot: float, r_usd: float, T: float
) -> FXForwardSensitivities:
    """Differentiate the forward with its strike and MXN rate held fixed.

    Args:
        notional_usd: Signed USD principal. A negative amount sells USD.
        spot: Current spot in MXN per USD.
        r_usd: Annual continuously compounded USD rate as a decimal.
        T: Time to settlement in years.

    Returns:
        Sensitivities to spot, log spot, and the USD rate, respectively.

    Raises:
        ValueError: If notional, spot, USD rate, or maturity are invalid.
    """
    if not isfinite(notional_usd):
        raise ValueError("notional must be finite")
    if not isfinite(spot) or spot <= 0.0:
        raise ValueError("spot must be finite and positive")

    spot_delta = notional_usd * _discount_factor(r_usd, T)
    log_fx_exposure = spot * spot_delta
    return FXForwardSensitivities(spot_delta, log_fx_exposure, -T * log_fx_exposure)
