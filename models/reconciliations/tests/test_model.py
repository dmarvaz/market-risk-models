"""Tests for source reconciliations."""

import pandas as pd

from models.reconciliations.model import reconcile_sources


def test_tolerances_classify_matches_and_breaks() -> None:
    """Differences inside and outside tolerance receive correct statuses."""
    source_a = pd.DataFrame({"instrument": ["Bond", "Swap"], "value": [100.0, 50.0]})
    source_b = pd.DataFrame({"instrument": ["Bond", "Swap"], "value": [100.005, 49.8]})
    report = reconcile_sources(source_a, source_b, {"Bond": 0.01, "Swap": 0.05})
    statuses = report.set_index("instrument")["status"]
    assert statuses["Bond"] == "matched"
    assert statuses["Swap"] == "break"
