"""Market, theta, new-trade, and residual P&L attribution."""

import pandas as pd


def explain_pnl(
    actual_pnl: float,
    market_moves: pd.DataFrame,
    theta_pnl: float = 0.0,
    new_trades_pnl: float = 0.0,
) -> pd.Series:
    """Explain observed P&L with first-order market sensitivities.

    Args:
        actual_pnl: Observed portfolio P&L between two dates.
        market_moves: Columns ``factor``, ``sensitivity``, and ``move``.
        theta_pnl: Carry and time-decay contribution.
        new_trades_pnl: P&L attributable to new or cancelled trades.

    Returns:
        Market, theta, new-trade, residual, and total contributions.
    """
    required = {"factor", "sensitivity", "move"}
    if not required.issubset(market_moves.columns):
        raise ValueError(f"market_moves require columns {sorted(required)}")
    market_pnl = float((market_moves["sensitivity"] * market_moves["move"]).sum())
    explained = market_pnl + theta_pnl + new_trades_pnl
    residual = actual_pnl - explained
    return pd.Series(
        {
            "market": market_pnl,
            "theta": float(theta_pnl),
            "new_trades": float(new_trades_pnl),
            "residual": residual,
            "total": float(actual_pnl),
        },
        name="pnl_explain",
    )
