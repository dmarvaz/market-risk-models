"""Concise risk summaries and matplotlib visualizations."""

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def create_risk_summary(
    var_by_class: pd.Series,
    es_by_class: pd.Series,
    component_var: pd.Series,
    backtesting: dict[str, Any],
    stress_results: pd.Series,
    top_n: int = 5,
) -> dict[str, object]:
    """Assemble the core tables required by a risk manager.

    Args:
        var_by_class: VaR indexed by asset class.
        es_by_class: ES indexed by asset class.
        component_var: Component VaR indexed by position.
        backtesting: Backtesting metrics and traffic light.
        stress_results: Scenario P&L indexed by scenario.
        top_n: Maximum number of contributors to retain.

    Returns:
        Headline, asset-class, contributor, backtesting, and stress sections.
    """
    aligned = pd.concat([var_by_class.rename("VaR"), es_by_class.rename("ES")], axis=1)
    top = component_var.sort_values(ascending=False).head(top_n).rename("component_var")
    headline = pd.Series(
        {
            "total_var": float(var_by_class.sum()),
            "total_es": float(es_by_class.sum()),
            "worst_stress": float(stress_results.min()),
            "exceptions": int(backtesting.get("exception_count", 0)),
        }
    )
    return {
        "headline": headline,
        "asset_class": aligned,
        "top_contributors": top,
        "backtesting": backtesting,
        "stress_tests": stress_results.sort_values(),
    }


def plot_risk_report(summary: dict[str, object]) -> Figure:
    """Plot asset-class risk, contributors, and stress P&L.

    Args:
        summary: Output from :func:`create_risk_summary`.

    Returns:
        Matplotlib figure with three panels.
    """
    asset_class = summary["asset_class"]
    contributors = summary["top_contributors"]
    stresses = summary["stress_tests"]
    if not isinstance(asset_class, pd.DataFrame) or not isinstance(contributors, pd.Series) or not isinstance(stresses, pd.Series):
        raise TypeError("summary contains invalid section types")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    asset_class.plot.bar(ax=axes[0], title="VaR and ES")
    contributors.plot.bar(ax=axes[1], title="Top Component VaR", color="#2A9D8F")
    stresses.plot.bar(ax=axes[2], title="Stress P&L", color="#E76F51")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    return figure
