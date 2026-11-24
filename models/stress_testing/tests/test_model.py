"""Tests for sensitivity-based stress testing."""

import numpy as np
import pandas as pd

from models.stress_testing.model import run_stress_tests


def test_custom_shock_matches_taylor_pnl() -> None:
    """Delta, gamma, and vega effects match their analytical expression."""
    sensitivities = pd.DataFrame(
        {"factor": ["EQUITY"], "delta": [100.0], "gamma": [20.0], "vega": [5.0]}
    )
    result = run_stress_tests(sensitivities, {"custom": {"EQUITY": (-0.1, 0.03)}})
    expected = 100.0 * -0.1 + 0.5 * 20.0 * 0.1**2 + 5.0 * 0.03
    assert np.isclose(result["pnl"].loc["custom"], expected)
    assert result["worst_scenario"] == "custom"
