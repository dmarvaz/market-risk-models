"""Tests for daily P&L explanation."""

import numpy as np
import pandas as pd

from models.pnl_explanation.model import explain_pnl


def test_simple_movements_are_explained_exactly() -> None:
    """Market, theta, and new trades reconcile to actual P&L."""
    moves = pd.DataFrame(
        {"factor": ["Equity", "Rates"], "sensitivity": [100.0, -200.0], "move": [0.02, 0.001]}
    )
    result = explain_pnl(2.1, moves, theta_pnl=0.1, new_trades_pnl=0.2)
    assert np.isclose(result["market"], 1.8)
    assert np.isclose(result["residual"], 0.0)
    assert np.isclose(result["total"], result[["market", "theta", "new_trades", "residual"]].sum())
