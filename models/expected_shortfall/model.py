"""Historical or simulated Expected Shortfall calculations."""

import numpy as np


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
