"""Tests for risk-manager reporting."""

import matplotlib.pyplot as plt
import pandas as pd

from models.risk_reporting.model import create_risk_summary, plot_risk_report


def test_summary_and_figure_contain_required_sections() -> None:
    """The report assembles tables and renders three panels."""
    summary = create_risk_summary(
        pd.Series({"Equity": 10.0, "FX": 4.0}),
        pd.Series({"Equity": 13.0, "FX": 5.0}),
        pd.Series({"Trade_A": 6.0, "Trade_B": 3.0}),
        {"exception_count": 2, "traffic_light": "green"},
        pd.Series({"Equity crash": -20.0, "FX shock": -7.0}),
    )
    figure = plot_risk_report(summary)
    assert summary["headline"]["total_var"] == 14.0
    assert len(figure.axes) == 3
    plt.close(figure)
