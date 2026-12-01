"""Historical or simulated Expected Shortfall calculations."""

from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray


def expected_shortfall(
    losses: np.ndarray, confidence: float = 0.975
) -> dict[str, float]:
    """Calculate VaR and the mean loss beyond VaR.

    Args:
        losses: Positive values represent losses.
        confidence: Loss confidence level.

    Returns:
        Dictionary containing VaR and Expected Shortfall.
    """
    values = np.asarray(losses, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("losses must be finite and non-empty")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")
    value_at_risk = float(np.quantile(values, confidence))
    tail = values[values >= value_at_risk]
    return {"var": value_at_risk, "expected_shortfall": float(tail.mean())}


def empirical_var_es(losses: ArrayLike, confidence: float) -> tuple[float, float]:
    """Calculate nearest-rank VaR and fractional-tail expected shortfall.

    Args:
        losses: Finite one-dimensional losses in scenario order.
        confidence: Loss confidence level strictly between zero and one.

    Returns:
        Tuple containing empirical VaR and expected shortfall.

    Raises:
        ValueError: If the losses or the confidence level are invalid.
    """
    var, es, _ = empirical_var_es_with_weights(losses, confidence)
    return var, es


def empirical_var_es_with_weights(
    losses: ArrayLike,
    confidence: float,
) -> tuple[float, float, NDArray[np.float64]]:
    """Calculate empirical VaR, ES, and the scenario weights used for ES.

    Args:
        losses: Finite one-dimensional losses in scenario order.
        confidence: Loss confidence level strictly between zero and one.

    Returns:
        VaR, ES, and normalized fractional tail weights in original scenario
        order. Ties are ranked in input order.

    Raises:
        ValueError: If losses are empty, non-finite, or not one-dimensional,
            or if the confidence level is outside (0, 1).
    """
    values = np.asarray(losses, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("losses must be finite, non-empty, and one-dimensional")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")

    order = np.argsort(values, kind="stable")
    ordered = values[order]
    n = values.size
    edges = np.arange(n + 1, dtype=np.float64) / n
    tail_mass_by_rank = np.maximum(0.0, edges[1:] - np.maximum(edges[:-1], confidence))
    tail_probability = 1.0 - confidence

    weights = np.empty_like(values)
    weights[order] = tail_mass_by_rank / tail_probability
    var = float(ordered[ceil(n * confidence) - 1])
    es = float(ordered @ tail_mass_by_rank / tail_probability)
    return var, es, weights
