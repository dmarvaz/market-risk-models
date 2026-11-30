"""Tests for the EOD process."""

import pandas as pd

from models.eod_architecture.model import (
    load_market_data,
    run_eod_process,
    validate_market_data,
)


def test_validation_catches_missing_and_outlier() -> None:
    """Validation detects designed upstream data failures."""
    prices = load_market_data()
    prices.iloc[5, 0] = float("nan")
    prices.iloc[100, 1] *= 10.0
    failures = validate_market_data(prices)
    assert any("missing" in failure for failure in failures)
    assert any("outlier" in failure for failure in failures)


def test_corrected_data_triggers_successful_rerun() -> None:
    """A corrected data set permits one controlled rerun."""
    clean = load_market_data()
    dirty = clean.copy()
    dirty.iloc[4, 0] = float("nan")
    result = run_eod_process(dirty, pd.Series(1.0, index=dirty.columns), clean)
    assert result["status"] == "completed"
    assert result["reruns"] == 1
