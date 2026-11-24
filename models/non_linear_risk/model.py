"""Delta, delta-gamma, and full-revaluation option loss distributions."""

import numpy as np
from scipy.stats import jarque_bera, kurtosis, norm, skew

from models.sensitivities_pnl.model import black_scholes_greeks, black_scholes_price


def _vector_call_price(
    spot: np.ndarray,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
) -> np.ndarray:
    """Vectorized Black-Scholes call values.

    Args:
        spot: Scenario spot prices.
        strike: Option strike.
        maturity: Time to expiry in years.
        rate: Risk-free rate.
        volatility: Annualized volatility.

    Returns:
        Scenario call values.
    """
    root_time = np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate + 0.5 * volatility**2) * maturity) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    return spot * norm.cdf(d1) - strike * np.exp(-rate * maturity) * norm.cdf(d2)


def simulate_option_losses(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    horizon_days: int = 10,
    n_sim: int = 50_000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Simulate linearized, quadratic, and repriced call-option losses.

    Args:
        spot: Initial underlying price.
        strike: Call strike.
        maturity: Time to expiry in years.
        rate: Risk-free rate.
        volatility: Annualized underlying volatility.
        horizon_days: Risk horizon in trading days.
        n_sim: Number of scenarios.
        seed: Random seed.

    Returns:
        Loss arrays for delta, delta-gamma, and full revaluation.
    """
    if horizon_days < 1 or horizon_days >= maturity * 252.0:
        raise ValueError("horizon must be positive and shorter than maturity")
    rng = np.random.default_rng(seed)
    time_step = horizon_days / 252.0
    normal_draws = rng.normal(size=n_sim)
    terminal_spot = spot * np.exp((rate - 0.5 * volatility**2) * time_step + volatility * np.sqrt(time_step) * normal_draws)
    spot_change = terminal_spot - spot
    initial = black_scholes_price(spot, strike, maturity, rate, volatility)
    greeks = black_scholes_greeks(spot, strike, maturity, rate, volatility)
    delta_pnl = greeks["delta"] * spot_change
    gamma_pnl = delta_pnl + 0.5 * greeks["gamma"] * spot_change**2
    final = _vector_call_price(terminal_spot, strike, maturity - time_step, rate, volatility)
    return {"delta": -delta_pnl, "delta_gamma": -gamma_pnl, "monte_carlo": initial - final}


def distribution_diagnostics(losses: np.ndarray) -> dict[str, float]:
    """Calculate skewness, excess kurtosis, and Jarque-Bera results.

    Args:
        losses: Simulated losses.

    Returns:
        Distribution diagnostics.
    """
    values = np.asarray(losses, dtype=float)
    result = jarque_bera(values)
    return {
        "skewness": float(skew(values, bias=False)),
        "excess_kurtosis": float(kurtosis(values, fisher=True, bias=False)),
        "jarque_bera_statistic": float(result.statistic),
        "jarque_bera_p_value": float(result.pvalue),
    }


def compare_option_var(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    confidence: float = 0.99,
    horizon_days: int = 10,
    n_sim: int = 50_000,
    seed: int = 42,
) -> dict[str, object]:
    """Compare option VaR approximations and distribution diagnostics.

    Args:
        spot: Initial underlying price.
        strike: Call strike.
        maturity: Time to expiry in years.
        rate: Risk-free rate.
        volatility: Annualized underlying volatility.
        confidence: Loss confidence level.
        horizon_days: Risk horizon in trading days.
        n_sim: Number of scenarios.
        seed: Random seed.

    Returns:
        VaR by method, full losses, and full-revaluation diagnostics.
    """
    losses = simulate_option_losses(spot, strike, maturity, rate, volatility, horizon_days, n_sim, seed)
    values = {name: float(np.quantile(sample, confidence)) for name, sample in losses.items()}
    return {"var": values, "losses": losses, "diagnostics": distribution_diagnostics(losses["monte_carlo"])}
