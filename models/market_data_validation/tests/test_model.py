"""Tests for market-data validation."""

from data.sample_data import dirty_prices
from models.market_data_validation.model import validate_market_data


def test_each_validation_check_detects_designed_problem() -> None:
    """The dirty sample triggers every supported quality control."""
    report = validate_market_data(dirty_prices(), outlier_mad=5.0, stale_days=2, jump_threshold=0.25)
    checks = set(report["check"])
    assert {"missing", "outlier", "stale", "jump"}.issubset(checks)
