"""Tests for stressed VaR."""

import numpy as np
import pandas as pd

from models.stressed_var.model import stressed_var


def test_explicit_stress_period_exceeds_recent_var() -> None:
    """A designed high-volatility period has greater VaR than calm history."""
    rng = np.random.default_rng(10)
    stress = rng.normal(-0.001, 0.04, size=(250, 2))
    calm = rng.normal(0.0002, 0.006, size=(500, 2))
    returns = pd.DataFrame(
        np.vstack([stress, calm]),
        index=pd.bdate_range("2008-01-02", periods=750),
        columns=["A", "B"],
    )
    result = stressed_var(
        returns,
        np.array([0.5, 0.5]),
        window=250,
        stress_start=returns.index[0],
        stress_end=returns.index[249],
    )
    assert result["stressed_var"] >= result["normal_var"]
