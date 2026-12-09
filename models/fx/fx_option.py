"""Price European options on USD/MXN with Garman–Kohlhagen."""

from dataclasses import dataclass
from math import copysign, erf, erfc, exp, inf, isfinite, log, pi, sqrt
from typing import Literal

OptionType = Literal["call", "put"]

_SQRT_TWO = sqrt(2.0)
_INV_SQRT_TWO_PI = 1.0 / sqrt(2.0 * pi)
_VOL_REL_TOL = 1e-13


@dataclass(frozen=True)
class FXOptionGreeks:
    """Store analytical sensitivities of the signed MXN position value.

    Attributes:
        delta: dV/dS, with spot quoted in MXN per USD.
        gamma: d²V/dS².
        vega_raw: dV/dσ per 1.00 of decimal volatility.
        vega_1pct: Vega per 0.01 of decimal volatility.
        theta: Calendar decay in MXN per day, -dV/dT divided by 365.
        rho_usd: dV/dr_usd per 1.00 of decimal USD rate.
    """

    delta: float
    gamma: float
    vega_raw: float
    vega_1pct: float
    theta: float
    rho_usd: float


def _discounted_terms(
    notional_usd: float,
    strike: float,
    spot: float,
    r_mxn: float,
    r_usd: float,
    T: float,
    option_type: OptionType,
) -> tuple[float, float, int]:
    """Validate inputs and return discounted spot, strike, and the payoff sign."""
    if not all(
        isfinite(value) for value in (notional_usd, spot, strike, r_mxn, r_usd, T)
    ):
        raise ValueError("notional, spot, strike, rates, and maturity must be finite")
    if spot <= 0.0 or strike <= 0.0 or T < 0.0:
        raise ValueError("spot and strike must be positive and maturity nonnegative")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    try:
        discounted_spot = spot * exp(-r_usd * T)
        discounted_strike = strike * exp(-r_mxn * T)
    except OverflowError as error:
        raise ValueError(
            "discounted spot and strike must be finite and positive"
        ) from error
    if not all(0.0 < value < inf for value in (discounted_spot, discounted_strike)):
        raise ValueError("discounted spot and strike must be finite and positive")
    return discounted_spot, discounted_strike, 1 if option_type == "call" else -1


def _d_terms(log_moneyness: float, total_volatility: float) -> tuple[float, float]:
    """Return d1 and d2 from log forward moneyness and σ√T."""
    if total_volatility == 0.0:
        limit = copysign(inf, log_moneyness) if log_moneyness else 0.0
        return limit, limit
    scaled_moneyness = log_moneyness / total_volatility
    half_volatility = 0.5 * total_volatility
    return scaled_moneyness + half_volatility, scaled_moneyness - half_volatility


def _normal_cdf(value: float) -> float:
    """Evaluate the standard normal CDF, including the lower tail."""
    return 0.5 * erfc(-value / _SQRT_TWO)


def _normal_pdf(value: float) -> float:
    """Evaluate the standard normal probability density."""
    return _INV_SQRT_TWO_PI * exp(-0.5 * value * value)


def _time_value(
    discounted_spot: float, discounted_strike: float, d1: float, d2: float
) -> float:
    """Return the common time value using the out-of-the-money option."""
    if discounted_spot == discounted_strike:
        return discounted_spot * erf(d1 / _SQRT_TWO)
    sign = 1 if discounted_spot < discounted_strike else -1
    value = sign * (
        discounted_spot * _normal_cdf(sign * d1)
        - discounted_strike * _normal_cdf(sign * d2)
    )
    return max(0.0, value)


def _vega_raw(
    notional_usd: float, discounted_spot: float, root_time: float, density: float
) -> float:
    """Return position vega in MXN per unit of decimal volatility."""
    return notional_usd * discounted_spot * density * root_time


def price_fx_option(
    notional_usd: float,
    strike: float,
    spot: float,
    r_mxn: float,
    r_usd: float,
    sigma: float,
    T: float,
    option_type: OptionType,
) -> float:
    """Value a European call or put on USD in MXN.

    Args:
        notional_usd: Signed USD notional. Positive values represent long options.
        strike: Contracted exchange rate in MXN per USD.
        spot: Current exchange rate in MXN per USD.
        r_mxn: Continuously compounded annual MXN rate as a decimal.
        r_usd: Continuously compounded annual USD rate as a decimal.
        sigma: Annualized volatility as a nonnegative decimal.
        T: Remaining time to expiration in years.
        option_type: The payoff on USD, either "call" or "put".

    Returns:
        Signed MXN present value. At expiry this equals the cash payoff.
        At zero volatility it equals the discounted deterministic payoff.

    Raises:
        ValueError: If the contract or market inputs are invalid.
    """
    discounted_spot, discounted_strike, sign = _discounted_terms(
        notional_usd, strike, spot, r_mxn, r_usd, T, option_type
    )
    if not isfinite(sigma) or sigma < 0.0:
        raise ValueError("volatility must be finite and nonnegative")

    intrinsic = max(sign * (discounted_spot - discounted_strike), 0.0)
    total_volatility = sigma * sqrt(T)
    if total_volatility == 0.0:
        return notional_usd * intrinsic

    log_moneyness = log(discounted_spot) - log(discounted_strike)
    d1, d2 = _d_terms(log_moneyness, total_volatility)
    value = intrinsic + _time_value(discounted_spot, discounted_strike, d1, d2)
    upper = discounted_spot if sign == 1 else discounted_strike
    return notional_usd * min(value, upper)


def fx_option_greeks(
    notional_usd: float,
    strike: float,
    spot: float,
    r_mxn: float,
    r_usd: float,
    sigma: float,
    T: float,
    option_type: OptionType,
) -> FXOptionGreeks:
    """Differentiate the option MTM with its contract terms held fixed.

    Args:
        notional_usd: Signed USD notional. Positive values represent long options.
        strike: Contracted exchange rate in MXN per USD.
        spot: Current exchange rate in MXN per USD.
        r_mxn: Continuously compounded annual MXN rate as a decimal.
        r_usd: Continuously compounded annual USD rate as a decimal.
        sigma: Positive annualized volatility as a decimal.
        T: Positive remaining time to expiration in years.
        option_type: The payoff on USD, either "call" or "put".

    Returns:
        Signed spot delta, gamma, both vegas, daily theta, and USD rho.

    Raises:
        ValueError: If inputs are invalid or σ√T is zero.
    """
    discounted_spot, discounted_strike, sign = _discounted_terms(
        notional_usd, strike, spot, r_mxn, r_usd, T, option_type
    )
    root_time = sqrt(T)
    total_volatility = sigma * root_time
    if not isfinite(sigma) or total_volatility <= 0.0:
        raise ValueError("analytical greeks require positive maturity and volatility")

    log_moneyness = log(discounted_spot) - log(discounted_strike)
    d1, d2 = _d_terms(log_moneyness, total_volatility)
    density = _normal_pdf(d1)
    spot_cdf = _normal_cdf(sign * d1)
    strike_cdf = _normal_cdf(sign * d2)
    usd_discount = discounted_spot / spot
    vega_raw = _vega_raw(notional_usd, discounted_spot, root_time, density)
    annual_theta = notional_usd * (
        -discounted_spot * density * sigma / (2.0 * root_time)
        + sign
        * (r_usd * discounted_spot * spot_cdf - r_mxn * discounted_strike * strike_cdf)
    )
    return FXOptionGreeks(
        delta=notional_usd * sign * usd_discount * spot_cdf,
        gamma=notional_usd * usd_discount * density / (spot * total_volatility),
        vega_raw=vega_raw,
        vega_1pct=vega_raw * 0.01,
        theta=annual_theta / 365.0,
        rho_usd=-notional_usd * sign * T * discounted_spot * spot_cdf,
    )


def implied_volatility(
    market_price: float,
    notional_usd: float,
    strike: float,
    spot: float,
    r_mxn: float,
    r_usd: float,
    T: float,
    option_type: OptionType,
    *,
    initial_volatility: float = 0.20,
) -> float:
    """Invert an MXN premium with bracketed Newton–Raphson and bisection.

    Args:
        market_price: Quoted signed MXN value of the whole position.
        notional_usd: Nonzero signed USD notional, positive for a long option.
        strike: Contracted exchange rate in MXN per USD.
        spot: Current exchange rate in MXN per USD.
        r_mxn: Continuously compounded annual MXN rate as a decimal.
        r_usd: Continuously compounded annual USD rate as a decimal.
        T: Positive remaining time to expiration in years.
        option_type: The payoff on USD, either "call" or "put".
        initial_volatility: Positive initial guess as a decimal.

    Returns:
        Annualized implied volatility as a decimal. The lower no-arbitrage
        price corresponds to zero volatility.

    Raises:
        ValueError: If inputs are invalid, the premium is outside the price
            bounds for a finite volatility, or the root cannot be represented.
    """
    discounted_spot, discounted_strike, sign = _discounted_terms(
        notional_usd, strike, spot, r_mxn, r_usd, T, option_type
    )
    if T == 0.0 or notional_usd == 0.0:
        raise ValueError(
            "implied volatility requires positive maturity and nonzero notional"
        )
    if not isfinite(initial_volatility) or initial_volatility <= 0.0:
        raise ValueError("initial volatility must be finite and positive")
    if not isfinite(market_price):
        raise ValueError("market price must be finite")

    notional = abs(notional_usd)
    premium = market_price if notional_usd > 0.0 else -market_price
    lower_price = notional * max(sign * (discounted_spot - discounted_strike), 0.0)
    upper_price = notional * (discounted_spot if sign == 1 else discounted_strike)
    if not lower_price <= premium < upper_price:
        raise ValueError(
            "premium must be within the finite-volatility no-arbitrage bounds"
        )
    if premium == lower_price:
        return 0.0

    target_time_value = premium - lower_price
    target_upper_gap = upper_price - premium
    use_upper_gap = target_upper_gap < target_time_value
    root_time = sqrt(T)
    log_moneyness = log(discounted_spot) - log(discounted_strike)

    def error_at(volatility: float) -> tuple[float, float]:
        """Compare the trial and quoted values using the closer price bound."""
        d1, d2 = _d_terms(log_moneyness, volatility * root_time)
        if use_upper_gap:
            gap = notional * (
                discounted_spot * _normal_cdf(-d1) + discounted_strike * _normal_cdf(d2)
            )
            return target_upper_gap - gap, d1
        time_value = notional * _time_value(discounted_spot, discounted_strike, d1, d2)
        return time_value - target_time_value, d1

    lower_vol = 0.0
    upper_vol = max(initial_volatility, 1.0 / root_time)
    while error_at(upper_vol)[0] < 0.0:
        upper_vol *= 2.0
        if not isfinite(upper_vol):
            raise ValueError("implied volatility exceeds the representable range")

    sigma = initial_volatility
    for _ in range(12):
        error, d1 = error_at(sigma)
        if error == 0.0:
            return sigma
        if error < 0.0:
            lower_vol = sigma
        else:
            upper_vol = sigma

        vega_raw = _vega_raw(notional, discounted_spot, root_time, _normal_pdf(d1))
        if vega_raw <= 0.0 or not isfinite(vega_raw):
            break
        next_sigma = sigma - error / vega_raw
        if not lower_vol < next_sigma < upper_vol:
            break
        if abs(next_sigma - sigma) <= _VOL_REL_TOL * sigma:
            return next_sigma
        sigma = next_sigma

    while True:
        width = upper_vol - lower_vol
        midpoint = lower_vol + 0.5 * width
        if width <= _VOL_REL_TOL * upper_vol or midpoint in (lower_vol, upper_vol):
            return midpoint
        error, _ = error_at(midpoint)
        if error == 0.0:
            return midpoint
        if error < 0.0:
            lower_vol = midpoint
        else:
            upper_vol = midpoint
