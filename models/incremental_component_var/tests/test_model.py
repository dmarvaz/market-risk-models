"""Tests for incremental and Component VaR."""

import numpy as np
import pandas as pd

from models.incremental_component_var.model import incremental_component_var


def test_component_var_sums_to_total() -> None:
    """Euler components add to homogeneous Gaussian VaR."""
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.multivariate_normal([0.0, 0.0], [[0.0004, 0.0001], [0.0001, 0.0002]], 2_000), columns=["A", "B"])
    result = incremental_component_var(returns, np.array([0.7, 0.3]))
    table = result["contributions"]
    assert np.isclose(table["component_var"].sum(), result["portfolio_var"])
    assert table.loc["A", "incremental_var"] > table.loc["B", "incremental_var"]
