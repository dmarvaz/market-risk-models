"""A small, observable end-of-day market-risk pipeline."""

import numpy as np
import pandas as pd


def load_market_data(seed: int = 42) -> pd.DataFrame:
    """Mock an upstream market-data load.

    Args:
        seed: Random seed for repeatability.

    Returns:
        Synthetic market-price history.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.01, size=(260, 3))
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(
        prices,
        index=pd.bdate_range("2024-01-02", periods=len(prices)),
        columns=["Equity", "Bond", "FX"],
    )


def validate_market_data(prices: pd.DataFrame, outlier_z: float = 8.0) -> list[str]:
    """Validate missing observations and extreme daily returns.

    Args:
        prices: Market-price history.
        outlier_z: Robust z-score threshold.

    Returns:
        Human-readable validation failures.
    """
    failures: list[str] = []
    if prices.empty:
        return ["market data is empty"]
    missing = prices.isna().sum()
    for column, count in missing[missing > 0].items():
        failures.append(f"{column}: {int(count)} missing value(s)")
    changes = prices.pct_change(fill_method=None)
    median = changes.median()
    mad = (changes - median).abs().median()
    robust_z = 0.6745 * (changes - median).abs().div(mad.replace(0.0, np.nan))
    for column, count in (robust_z > outlier_z).sum().items():
        if count:
            failures.append(f"{column}: {int(count)} return outlier(s)")
    return failures


def _price_positions(prices: pd.DataFrame, positions: pd.Series) -> float:
    """Mock the pricing stage.

    Args:
        prices: Validated market-price history.
        positions: Instrument quantities.

    Returns:
        Current portfolio value.
    """
    return float(prices.iloc[-1].mul(positions).sum())


def _calculate_risk(prices: pd.DataFrame, positions: pd.Series) -> float:
    """Mock a 99% historical VaR risk stage.

    Args:
        prices: Validated market-price history.
        positions: Instrument quantities.

    Returns:
        Portfolio historical VaR.
    """
    pnl = prices.diff().mul(positions, axis=1).sum(axis=1).dropna()
    return float(np.quantile(-pnl, 0.99))


def run_eod_process(
    prices: pd.DataFrame | None = None,
    positions: pd.Series | None = None,
    corrected_prices: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Run load, validation, pricing, risk, reconciliation, and reporting.

    Args:
        prices: Optional upstream market data.
        positions: Optional instrument quantities.
        corrected_prices: Optional corrected data used for one simulated rerun.

    Returns:
        Stage results, status, and rerun count.
    """
    market_data = load_market_data() if prices is None else prices.copy()
    portfolio = pd.Series(1.0, index=market_data.columns) if positions is None else positions
    failures = validate_market_data(market_data)
    reruns = 0
    if failures and corrected_prices is not None:
        market_data = corrected_prices.copy()
        failures = validate_market_data(market_data)
        reruns = 1
    if failures:
        return {"status": "failed_validation", "validation": failures, "reruns": reruns}
    value = _price_positions(market_data, portfolio)
    value_check = float(market_data.iloc[-1].dot(portfolio))
    risk = _calculate_risk(market_data, portfolio)
    return {
        "status": "completed",
        "validation": [],
        "pricing": value,
        "risk": risk,
        "reconciliation_difference": value - value_check,
        "report": pd.Series({"portfolio_value": value, "var_99": risk}),
        "reruns": reruns,
    }
