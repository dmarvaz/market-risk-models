"""Tolerance-based reconciliation between front-office and risk sources."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def reconcile_sources(
    source_a: pd.DataFrame,
    source_b: pd.DataFrame,
    tolerances: Mapping[str, float] | None = None,
    default_tolerance: float = 0.01,
) -> pd.DataFrame:
    """Compare instrument values from two sources.

    Args:
        source_a: Columns ``instrument`` and ``value`` for the first source.
        source_b: Columns ``instrument`` and ``value`` for the second source.
        tolerances: Optional absolute tolerance by instrument.
        default_tolerance: Fallback absolute tolerance.

    Returns:
        Complete reconciliation report with break statuses.
    """
    required = {"instrument", "value"}
    if not required.issubset(source_a.columns) or not required.issubset(source_b.columns):
        raise ValueError("both sources require instrument and value columns")
    if default_tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    merged = source_a.merge(source_b, on="instrument", how="outer", suffixes=("_a", "_b"))
    mapping = {} if tolerances is None else dict(tolerances)
    merged["tolerance"] = merged["instrument"].map(mapping).fillna(default_tolerance)
    merged["difference"] = merged["value_a"] - merged["value_b"]
    complete = merged[["value_a", "value_b"]].notna().all(axis=1)
    merged["within_tolerance"] = complete & (
        merged["difference"].abs() <= merged["tolerance"] + np.finfo(float).eps
    )
    merged["status"] = np.where(~complete, "missing", np.where(merged["within_tolerance"], "matched", "break"))
    return merged.sort_values("instrument", ignore_index=True)
