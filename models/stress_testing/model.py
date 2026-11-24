"""Deterministic market stress scenarios evaluated with sensitivities."""

from collections.abc import Mapping

import pandas as pd

Shock = float | tuple[float, float]
ScenarioSet = Mapping[str, Mapping[str, Shock]]

PREDEFINED_SCENARIOS: dict[str, dict[str, Shock]] = {
    "rates_up_100bps": {"RATES": (0.01, 0.0)},
    "rates_down_100bps": {"RATES": (-0.01, 0.0)},
    "equity_down_20pct": {"EQUITY": (-0.20, 0.10)},
    "fx_up_15pct": {"FX": (0.15, 0.02)},
    "fx_down_15pct": {"FX": (-0.15, 0.02)},
    "commodity_up_30pct": {"COMMODITY": (0.30, 0.08)},
    "commodity_down_30pct": {"COMMODITY": (-0.30, 0.08)},
}


def run_stress_tests(
    sensitivities: pd.DataFrame,
    scenarios: ScenarioSet | None = None,
) -> dict[str, object]:
    """Calculate stressed P&L using delta, gamma, and vega.

    Args:
        sensitivities: Columns ``factor``, ``delta``, ``gamma``, and ``vega``.
        scenarios: Optional mapping from scenario to factor shocks. A shock is
            either a spot shock or ``(spot shock, volatility shock)``.

    Returns:
        P&L by scenario and the most adverse scenario name.
    """
    required = {"factor", "delta", "gamma", "vega"}
    if not required.issubset(sensitivities.columns):
        raise ValueError(f"sensitivities require columns {sorted(required)}")
    active = PREDEFINED_SCENARIOS if scenarios is None else scenarios
    results: dict[str, float] = {}
    for scenario_name, factor_shocks in active.items():
        pnl = 0.0
        for row in sensitivities.itertuples(index=False):
            raw_shock = factor_shocks.get(str(row.factor), 0.0)
            spot_shock, volatility_shock = (
                raw_shock if isinstance(raw_shock, tuple) else (raw_shock, 0.0)
            )
            pnl += (
                float(row.delta) * spot_shock
                + 0.5 * float(row.gamma) * spot_shock**2
                + float(row.vega) * volatility_shock
            )
        results[scenario_name] = pnl
    if not results:
        raise ValueError("at least one scenario is required")
    pnl_series = pd.Series(results, name="stressed_pnl")
    worst = str(pnl_series.idxmin())
    return {"pnl": pnl_series, "worst_scenario": worst, "worst_pnl": float(pnl_series.min())}
