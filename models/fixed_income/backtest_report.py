"""Report out-of-sample fixed-income VaR on historical Treasury yields."""

from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from .backtesting_engine import FixedIncomeBacktestResult, run_fixed_income_backtest
from .bond import bond_cashflows
from .data_ingestion import load_quote_history


def _print_summary(result: FixedIncomeBacktestResult) -> None:
    """Print the evaluation period and VaR diagnostics.

    Args:
        result: Date-aligned backtest output and test statistics.
    """
    basel_count = (
        str(result.basel_exception_count)
        if result.basel_exception_count is not None
        else "unavailable"
    )
    traffic_light = result.traffic_light or "unavailable"
    print(
        f"Evaluated period: {result.dates[0]} to {result.dates[-1]} "
        f"({result.dates.size:,} sessions)"
    )
    print(f"Exceptions (full period): {result.exception_count}")
    print(f"Exceptions (last 250 evaluated sessions): {basel_count}")
    print(f"Basel traffic light: {traffic_light}")
    print(f"Kupiec p-value: {result.kupiec['p_value']:.6f}")
    print(f"Christoffersen p-value: {result.christoffersen['p_value']:.6f}")


def _save_chart(result: FixedIncomeBacktestResult, destination: Path) -> None:
    """Render realized losses, rolling VaR, and exceptions to a PNG.

    Args:
        result: Backtest output for the dates to plot.
        destination: Output path for the chart.
    """
    figure = Figure(figsize=(11.5, 5.1), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce4ec", linewidth=0.7)
    axis.axhline(0.0, color="#8796a5", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a9b6c4")

    axis.plot(
        result.dates,
        result.losses,
        color="#446b91",
        linewidth=0.9,
        label="Realized loss",
    )
    axis.plot(
        result.dates,
        result.var,
        color="#b66814",
        linewidth=1.8,
        label="Rolling 99% VaR",
    )
    axis.scatter(
        result.dates[result.exceptions],
        result.losses[result.exceptions],
        color="#b42318",
        edgecolors="white",
        linewidths=0.7,
        s=32,
        zorder=4,
        label="VaR exception",
    )

    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.margins(x=0.015, y=0.10)
    axis.set_title("Realized loss vs. rolling 99% historical VaR", loc="left", pad=12)
    axis.set_ylabel("USD")
    axis.legend(loc="upper right", ncols=3, fontsize=9)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_png = Path(staging_dir) / destination.name
        figure.savefig(staged_png, dpi=175, facecolor="white")
        staged_png.replace(destination)


def main() -> None:
    """Run the Treasury-yield backtest and write the report chart."""
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "reference" / "us_treasury_1y_2y.csv"
    destination = project_root / "docs" / "fixed_income_backtest.png"

    history = load_quote_history(data_path)
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    result = run_fixed_income_backtest(history, cashflows)
    _print_summary(result)
    _save_chart(result, destination)
    print(f"Chart: {destination.relative_to(project_root)}")


if __name__ == "__main__":
    main()

