"""GEV block maxima and GPD peaks-over-threshold estimators."""

import numpy as np
from scipy.optimize import minimize


def _gpd_nll(parameters: np.ndarray, excesses: np.ndarray) -> float:
    """Calculate the GPD negative log likelihood.

    Args:
        parameters: Shape and log-scale.
        excesses: Positive threshold excesses.

    Returns:
        Negative log likelihood or infinity outside support.
    """
    shape, log_scale = parameters
    scale = np.exp(log_scale)
    support = 1.0 + shape * excesses / scale
    if scale <= 0.0 or np.any(support <= 0.0):
        return float("inf")
    if abs(shape) < 1e-7:
        return float(len(excesses) * log_scale + excesses.sum() / scale)
    return float(len(excesses) * log_scale + (1.0 / shape + 1.0) * np.log(support).sum())


def fit_gpd(excesses: np.ndarray) -> dict[str, float]:
    """Fit a Generalized Pareto Distribution by MLE.

    Args:
        excesses: Positive losses above a threshold after threshold subtraction.

    Returns:
        Shape, scale, log likelihood, and optimizer status.
    """
    values = np.asarray(excesses, dtype=float).reshape(-1)
    if values.size < 20 or np.any(values < 0.0) or not np.isfinite(values).all():
        raise ValueError("at least 20 finite non-negative excesses are required")
    result = minimize(
        _gpd_nll,
        x0=np.array([0.1, np.log(max(values.mean(), 1e-8))]),
        args=(values,),
        method="Nelder-Mead",
        options={"maxiter": 10_000, "xatol": 1e-9, "fatol": 1e-9},
    )
    if not result.success:
        raise RuntimeError("GPD optimization failed")
    return {"shape": float(result.x[0]), "scale": float(np.exp(result.x[1])), "log_likelihood": float(-result.fun), "success": True}


def _gev_nll(parameters: np.ndarray, maxima: np.ndarray) -> float:
    """Calculate the GEV negative log likelihood.

    Args:
        parameters: Shape, location, and log-scale.
        maxima: Block maximum observations.

    Returns:
        Negative log likelihood or infinity outside support.
    """
    shape, location, log_scale = parameters
    scale = np.exp(log_scale)
    standardized = (maxima - location) / scale
    support = 1.0 + shape * standardized
    if np.any(support <= 0.0):
        return float("inf")
    if abs(shape) < 1e-7:
        return float(len(maxima) * log_scale + np.sum(standardized + np.exp(-standardized)))
    return float(len(maxima) * log_scale + np.sum((1.0 + 1.0 / shape) * np.log(support) + support ** (-1.0 / shape)))


def fit_gev(losses: np.ndarray, block_size: int = 20) -> dict[str, float | np.ndarray]:
    """Fit a GEV distribution to non-overlapping block maxima.

    Args:
        losses: Daily loss observations.
        block_size: Observations per block.

    Returns:
        GEV parameters and block maxima.
    """
    values = np.asarray(losses, dtype=float).reshape(-1)
    block_count = len(values) // block_size
    if block_size < 2 or block_count < 20:
        raise ValueError("at least 20 complete blocks are required")
    maxima = values[: block_count * block_size].reshape(block_count, block_size).max(axis=1)
    result = minimize(
        _gev_nll,
        x0=np.array([0.1, np.median(maxima), np.log(max(np.std(maxima), 1e-8))]),
        args=(maxima,),
        method="Nelder-Mead",
        options={"maxiter": 20_000, "xatol": 1e-9, "fatol": 1e-9},
    )
    if not result.success:
        raise RuntimeError("GEV optimization failed")
    return {
        "shape": float(result.x[0]),
        "location": float(result.x[1]),
        "scale": float(np.exp(result.x[2])),
        "block_maxima": maxima,
    }


def hill_estimator(losses: np.ndarray, k: int) -> float:
    """Estimate a positive heavy-tail index from the largest observations.

    Args:
        losses: Positive loss observations.
        k: Number of upper order statistics.

    Returns:
        Hill tail-index estimate.
    """
    values = np.sort(np.asarray(losses, dtype=float).reshape(-1))
    if np.any(values <= 0.0) or not 1 <= k < len(values):
        raise ValueError("losses must be positive and k must be valid")
    threshold = values[-k - 1]
    return float(np.mean(np.log(values[-k:]) - np.log(threshold)))


def pot_risk(
    losses: np.ndarray,
    confidence: float = 0.999,
    threshold_quantile: float = 0.95,
) -> dict[str, float]:
    """Estimate extreme VaR and ES with Peaks Over Threshold.

    Args:
        losses: Positive loss observations.
        confidence: Extreme quantile level above the threshold quantile.
        threshold_quantile: Empirical threshold selection quantile.

    Returns:
        Threshold, exceedance rate, GPD parameters, VaR, and ES.
    """
    values = np.asarray(losses, dtype=float).reshape(-1)
    if not 0.0 < threshold_quantile < confidence < 1.0:
        raise ValueError("quantiles must satisfy 0 < threshold < confidence < 1")
    threshold = float(np.quantile(values, threshold_quantile))
    excesses = values[values > threshold] - threshold
    fit = fit_gpd(excesses)
    shape = float(fit["shape"])
    scale = float(fit["scale"])
    exceedance_rate = len(excesses) / len(values)
    tail_probability_ratio = (1.0 - confidence) / exceedance_rate
    if abs(shape) < 1e-7:
        value_at_risk = threshold - scale * np.log(tail_probability_ratio)
    else:
        value_at_risk = threshold + scale / shape * (tail_probability_ratio ** (-shape) - 1.0)
    expected_shortfall = float("inf") if shape >= 1.0 else (value_at_risk + scale - shape * threshold) / (1.0 - shape)
    return {
        "threshold": threshold,
        "exceedance_rate": exceedance_rate,
        "shape": shape,
        "scale": scale,
        "var": float(value_at_risk),
        "expected_shortfall": float(expected_shortfall),
    }
