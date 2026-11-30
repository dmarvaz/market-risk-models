"""Historical or simulated Expected Shortfall calculations."""

import numpy as np
from numpy.typing import ArrayLike


def expected_shortfall(losses: np.ndarray, confidence: float = 0.975) -> dict[str, float]:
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
    """Compute empirical VaR and ES using the step-quantile convention.

    Args:
        losses: Nonempty one-dimensional sample of finite losses, defined
            as negative P&L.
        confidence: Confidence level strictly between zero and one.

    Returns:
        VaR at order statistic ceil(n * confidence), followed by ES.
        ES averages the upper tail with fractional weight at its cutoff.

    Raises:
        ValueError: The sample or confidence is invalid.
    """
    sample = np.asarray(losses, dtype=np.float64)
    if sample.ndim != 1 or sample.size == 0 or not np.isfinite(sample).all():
        raise ValueError("losses must be a nonempty vector of finite values")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one")

    ordered = np.sort(sample)
    rank = int(np.ceil(ordered.size * confidence))
    var = float(ordered[rank - 1])

    tail_mass = ordered.size * (1.0 - confidence)
    tail_count = int(np.ceil(tail_mass))
    tail = ordered[-tail_count:]
    weights = np.ones(tail_count, dtype=np.float64)
    weights[0] = tail_mass - (tail_count - 1)
    es = float((weights / tail_mass) @ tail)
    return var, es
