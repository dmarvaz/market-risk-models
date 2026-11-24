"""Missing, outlier, stale-price, and day-over-day jump checks."""

import numpy as np
import pandas as pd


def _long_flags(prices: pd.DataFrame, flags: pd.DataFrame, check: str) -> pd.DataFrame:
    """Convert a boolean flag matrix to a long report.

    Args:
        prices: Original price matrix.
        flags: Boolean flags aligned to prices.
        check: Validation check name.

    Returns:
        Long-form validation rows.
    """
    locations = np.argwhere(flags.to_numpy(dtype=bool))
    rows = [
        {
            "date": prices.index[row],
            "instrument": prices.columns[column],
            "check": check,
            "value": prices.iat[row, column],
        }
        for row, column in locations
    ]
    return pd.DataFrame(rows, columns=["date", "instrument", "check", "value"])


def validate_market_data(
    prices: pd.DataFrame,
    outlier_mad: float = 8.0,
    stale_days: int = 2,
    jump_threshold: float = 0.25,
) -> pd.DataFrame:
    """Run four standard market-data validation controls.

    Args:
        prices: Price history with dates on rows and instruments on columns.
        outlier_mad: Robust-z threshold for price-change outliers.
        stale_days: Consecutive unchanged observations needed for a stale flag.
        jump_threshold: Absolute percentage-change threshold.

    Returns:
        Long-form report containing one row per flag.
    """
    if prices.empty or stale_days < 1 or jump_threshold <= 0.0:
        raise ValueError("invalid prices or thresholds")
    missing = prices.isna()
    returns = prices.pct_change(fill_method=None)
    center = returns.median()
    mad = (returns - center).abs().median().replace(0.0, np.nan)
    robust_z = 0.6745 * (returns - center).abs().div(mad)
    outliers = robust_z > outlier_mad
    jumps = returns.abs() > jump_threshold
    unchanged = prices.eq(prices.shift(1)) & prices.notna()
    stale = pd.DataFrame(False, index=prices.index, columns=prices.columns)
    for column in prices.columns:
        groups = (~unchanged[column]).cumsum()
        run_length = unchanged[column].groupby(groups).cumsum()
        stale[column] = run_length >= stale_days
    reports = [
        _long_flags(prices, missing, "missing"),
        _long_flags(prices, outliers, "outlier"),
        _long_flags(prices, stale, "stale"),
        _long_flags(prices, jumps, "jump"),
    ]
    return pd.concat(reports, ignore_index=True).sort_values(
        ["date", "instrument", "check"], ignore_index=True
    )
