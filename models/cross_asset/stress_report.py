"""Compare unhedged and hedged stress P&L at the last common market close."""

from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from models.fixed_income.bond import bond_cashflows

from .factor_model import load_factor_history
from .stress_engine import StressResult, StressScenario, evaluate_stress_scenarios

_ADVERSE = StressScenario("Adverse (MXN Rally + US Hike)", 0.01, 0.01, -0.15)
_SCENARIOS = (
    StressScenario("Risk-Off", 0.01, 0.01, 0.15),
    _ADVERSE,
    StressScenario("Parallel US Hike", 0.01, 0.01, 0.0),
)


def _print_pnl(results: tuple[StressResult, ...]) -> None:
    """Print full revaluation and first-order attribution for each position.

    Args:
        results: Scenario P&L in MXN, in display order.
    """
    print("\nStress P&L (MXN)")
    print(
        f"{'Scenario':<31} {'Position':<14} {'Full reval':>15} {'Rates (1st)':>15} "
        f"{'FX (1st)':>15} {'Taylor 1st':>15} {'Residual':>15}"
    )
    for result in results:
        positions = (
            ("Bond only", result.bond),
            ("Forward only", result.forward),
            ("Hedged book", result.hedged),
        )
        for position, pnl in positions:
            print(
                f"{result.scenario.name:<31} {position:<14} "
                f"{pnl.full_revaluation:>z15,.2f} {pnl.rates_pnl:>z15,.2f} "
                f"{pnl.fx_pnl:>z15,.2f} {pnl.taylor:>z15,.2f} {pnl.residual:>z15,.2f}"
            )


def _save_waterfall(result: StressResult, close_date: str, destination: Path) -> None:
    """Render the adverse scenario waterfall with Agg and save it atomically.

    Args:
        result: Adverse scenario and its P&L attribution in MXN.
        close_date: ISO date of the common valuation snapshot.
        destination: Path of the waterfall PNG.
    """
    bond, forward, hedged = result.bond, result.forward, result.hedged
    steps = (
        ("US rates\nBond", bond.rates_pnl, False),
        ("USD/MXN\nBond", bond.fx_pnl, False),
        ("Cross term + curvature\nBond", bond.residual, False),
        ("Unhedged bond\nFull reval", bond.full_revaluation, True),
        ("US rates\nForward", forward.rates_pnl, False),
        ("USD/MXN\nForward", forward.fx_pnl, False),
        ("Cross term + curvature\nForward", forward.residual, False),
        ("Hedged book\nFull reval", hedged.full_revaluation, True),
    )

    figure = Figure(figsize=(13.0, 5.7))
    FigureCanvasAgg(figure)
    figure.set_layout_engine("constrained", w_pad=0.12, h_pad=0.09)
    axis = figure.add_subplot()
    figure.suptitle(
        result.scenario.name,
        x=0.061,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#172e42",
    )
    scenario = result.scenario
    axis.set_title(
        f"Base close {close_date}  ·  USD/MXN {scenario.fx_return:+.0%}"
        f"  ·  US 1Y {scenario.dq1 * 10_000:+.0f} bp"
        f"  ·  US 2Y {scenario.dq2 * 10_000:+.0f} bp",
        loc="left",
        pad=12,
        color="#40566b",
    )

    bar_width = 0.66
    running = 0.0
    for index, (_, pnl, is_total) in enumerate(steps):
        value = pnl / 1_000_000.0
        if is_total:
            start, end = 0.0, value
            color = "#284764"
        else:
            start, end = running, running + value
            color = "#15796a" if value >= 0.0 else "#ad4539"

        axis.bar(
            index,
            abs(end - start),
            bottom=min(start, end),
            width=bar_width,
            color=color,
        )
        axis.annotate(
            f"{value:+.3f}",
            (index, end),
            xytext=(0, 6 if value >= 0.0 else -6),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0.0 else "top",
            fontsize=10,
            fontweight="bold" if is_total else "normal",
            color="#172e42",
        )
        if index < len(steps) - 1:
            axis.hlines(
                end,
                index + bar_width / 2,
                index + 1 - bar_width / 2,
                colors="#8b9aa9",
                linewidth=0.8,
                linestyles="dashed",
            )
        running = end

    axis.set_xticks(list(range(len(steps))), [label for label, _, _ in steps])
    axis.tick_params(axis="x", length=0, pad=8)
    axis.set_ylabel("P&L (MXN millions)")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce4ec", linewidth=0.7)
    axis.axhline(0.0, color="#8194a6", linewidth=0.9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a9b6c4")
    axis.use_sticky_edges = False
    axis.margins(x=0.025, y=0.15)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_png = Path(staging_dir) / destination.name
        figure.savefig(staged_png, dpi=175, facecolor="white")
        staged_png.replace(destination)


def main() -> None:
    """Load aligned Treasury and FIX data, print stress P&L, and save the chart."""
    project_root = Path(__file__).resolve().parents[2]
    reference_dir = project_root / "data" / "reference"
    destination = project_root / "docs" / "fixed_income_stress_waterfall.png"
    history = load_factor_history(
        reference_dir / "us_treasury_1y_2y.csv", reference_dir / "banxico_usdmxn.csv"
    )
    close_date = str(history.dates[-1])
    quotes = (float(history.quotes[-1, 0]), float(history.quotes[-1, 1]))
    spot = float(history.fx_rates[-1])
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    run = evaluate_stress_scenarios(quotes, cashflows, spot, _SCENARIOS)

    print(
        f"Common close {close_date} | USD 1Y {quotes[0]:.2%} | "
        f"USD 2Y {quotes[1]:.2%} | FIX {spot:.4f} MXN/USD"
    )
    print(
        f"1Y forward | signed notional {run.forward_notional_usd:,.2f} USD | "
        f"strike {run.forward_strike:.6f} MXN/USD"
    )
    _print_pnl(run.results)
    adverse = next(result for result in run.results if result.scenario == _ADVERSE)
    _save_waterfall(adverse, close_date, destination)
    print(f"\nChart saved to {destination.relative_to(project_root)}")


if __name__ == "__main__":
    main()
