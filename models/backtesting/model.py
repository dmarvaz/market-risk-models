"""Kupiec coverage and Christoffersen independence tests."""

import numpy as np
from scipy.stats import chi2


def _xlogy(count: int, probability: float) -> float:
    """Return a numerically safe binomial log-likelihood term.

    Args:
        count: Event count.
        probability: Event probability.

    Returns:
        Log-likelihood contribution.
    """
    if count == 0:
        return 0.0
    return float(count * np.log(np.clip(probability, 1e-12, 1.0 - 1e-12)))


def kupiec_test(exceptions: np.ndarray, confidence: float = 0.99) -> dict[str, float]:
    """Run the unconditional-coverage likelihood-ratio test.

    Args:
        exceptions: Boolean exception indicators.
        confidence: VaR confidence level.

    Returns:
        LR statistic, p-value, and exception rate.
    """
    hits = np.asarray(exceptions, dtype=bool).reshape(-1)
    if hits.size < 2 or not 0.0 < confidence < 1.0:
        raise ValueError("invalid exceptions or confidence")
    count = int(hits.sum())
    rate = count / hits.size
    expected = 1.0 - confidence
    null_ll = _xlogy(count, expected) + _xlogy(hits.size - count, 1.0 - expected)
    fitted_ll = _xlogy(count, rate) + _xlogy(hits.size - count, 1.0 - rate)
    statistic = max(0.0, -2.0 * (null_ll - fitted_ll))
    return {"statistic": statistic, "p_value": float(chi2.sf(statistic, 1)), "exception_rate": rate}


def christoffersen_test(exceptions: np.ndarray) -> dict[str, float]:
    """Test first-order independence of VaR exceptions.

    Args:
        exceptions: Boolean exception indicators.

    Returns:
        LR statistic and p-value.
    """
    hits = np.asarray(exceptions, dtype=int).reshape(-1)
    if hits.size < 3:
        raise ValueError("at least three observations are required")
    previous = hits[:-1]
    current = hits[1:]
    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    independent_ll = _xlogy(n01 + n11, pi) + _xlogy(n00 + n10, 1.0 - pi)
    markov_ll = (
        _xlogy(n01, pi0)
        + _xlogy(n00, 1.0 - pi0)
        + _xlogy(n11, pi1)
        + _xlogy(n10, 1.0 - pi1)
    )
    statistic = max(0.0, -2.0 * (independent_ll - markov_ll))
    return {"statistic": statistic, "p_value": float(chi2.sf(statistic, 1))}


def backtest_var(
    losses: np.ndarray,
    var_estimates: np.ndarray | float,
    confidence: float = 0.99,
) -> dict[str, object]:
    """Backtest a VaR series and assign a Basel traffic-light zone.

    Args:
        losses: Realized losses.
        var_estimates: Scalar or observation-aligned VaR estimates.
        confidence: VaR confidence level.

    Returns:
        Exceptions, test results, count, and traffic-light zone.
    """
    observed = np.asarray(losses, dtype=float).reshape(-1)
    forecasts = np.broadcast_to(np.asarray(var_estimates, dtype=float), observed.shape)
    exceptions = observed > forecasts
    count = int(exceptions.sum())
    zone = "green" if count <= 4 else "yellow" if count <= 9 else "red"
    return {
        "exceptions": exceptions,
        "exception_count": count,
        "kupiec": kupiec_test(exceptions, confidence),
        "christoffersen": christoffersen_test(exceptions),
        "traffic_light": zone,
    }
