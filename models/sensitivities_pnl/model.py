"""European option pricing, Greeks, and daily P&L decomposition."""

from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
) -> tuple[float, float]:
    """Calculate Black-Scholes d1 and d2.

    Args:
        spot: Current underlying price.
        strike: Option strike.
        maturity: Time to expiry in years.
        rate: Continuously compounded risk-free rate.
        volatility: Annualized volatility.

    Returns:
        The ``d1`` and ``d2`` terms.
    """
    if min(spot, strike, maturity, volatility) <= 0.0:
        raise ValueError("spot, strike, maturity, and volatility must be positive")
    d1 = (np.log(spot / strike) + (rate + 0.5 * volatility**2) * maturity) / (
        volatility * np.sqrt(maturity)
    )
    return float(d1), float(d1 - volatility * np.sqrt(maturity))


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
) -> float:
    """Price a European option without dividends.

    Args:
        spot: Current underlying price.
        strike: Option strike.
        maturity: Time to expiry in years.
        rate: Continuously compounded risk-free rate.
        volatility: Annualized volatility.
        option_type: ``call`` or ``put``.

    Returns:
        Black-Scholes option value.
    """
    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility)
    discount = np.exp(-rate * maturity)
    if option_type == "call":
        return float(spot * norm.cdf(d1) - strike * discount * norm.cdf(d2))
    if option_type == "put":
        return float(strike * discount * norm.cdf(-d2) - spot * norm.cdf(-d1))
    raise ValueError("option_type must be call or put")


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
) -> dict[str, float]:
    """Calculate delta, gamma, vega, theta, and rho.

    Args:
        spot: Current underlying price.
        strike: Option strike.
        maturity: Time to expiry in years.
        rate: Continuously compounded risk-free rate.
        volatility: Annualized volatility.
        option_type: ``call`` or ``put``.

    Returns:
        Dictionary of annual-unit Black-Scholes Greeks.
    """
    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility)
    density = norm.pdf(d1)
    discount = np.exp(-rate * maturity)
    gamma = density / (spot * volatility * np.sqrt(maturity))
    vega = spot * density * np.sqrt(maturity)
    if option_type == "call":
        delta = norm.cdf(d1)
        theta = -spot * density * volatility / (2.0 * np.sqrt(maturity)) - rate * strike * discount * norm.cdf(d2)
        rho = strike * maturity * discount * norm.cdf(d2)
    elif option_type == "put":
        delta = norm.cdf(d1) - 1.0
        theta = -spot * density * volatility / (2.0 * np.sqrt(maturity)) + rate * strike * discount * norm.cdf(-d2)
        rho = -strike * maturity * discount * norm.cdf(-d2)
    else:
        raise ValueError("option_type must be call or put")
    return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega), "theta": float(theta), "rho": float(rho)}


def explain_option_pnl(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    spot_change: float,
    volatility_change: float,
    rate_change: float,
    elapsed_time: float = 1.0 / 252.0,
    option_type: OptionType = "call",
) -> dict[str, float]:
    """Decompose exact one-period option P&L into Greek effects.

    Args:
        spot: Initial underlying price.
        strike: Option strike.
        maturity: Initial time to expiry in years.
        rate: Initial risk-free rate.
        volatility: Initial annualized volatility.
        spot_change: Absolute underlying price change.
        volatility_change: Absolute volatility change.
        rate_change: Absolute interest-rate change.
        elapsed_time: Calendar time elapsed in years.
        option_type: ``call`` or ``put``.

    Returns:
        Delta, gamma, vega, theta, rho, residual, and total P&L.
    """
    if not 0.0 < elapsed_time < maturity:
        raise ValueError("elapsed_time must be positive and below maturity")
    greeks = black_scholes_greeks(spot, strike, maturity, rate, volatility, option_type)
    initial = black_scholes_price(spot, strike, maturity, rate, volatility, option_type)
    final = black_scholes_price(
        spot + spot_change,
        strike,
        maturity - elapsed_time,
        rate + rate_change,
        volatility + volatility_change,
        option_type,
    )
    components = {
        "delta": greeks["delta"] * spot_change,
        "gamma": 0.5 * greeks["gamma"] * spot_change**2,
        "vega": greeks["vega"] * volatility_change,
        "theta": greeks["theta"] * elapsed_time,
        "rho": greeks["rho"] * rate_change,
    }
    total = final - initial
    components["residual"] = total - sum(components.values())
    components["total_pnl"] = total
    return components
