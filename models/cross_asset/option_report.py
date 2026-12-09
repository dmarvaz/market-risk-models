"""Report FX option stress P&L and the terminal FX hedge profiles."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from models.fixed_income.bond import bond_cashflows

from .factor_model import load_factor_history
from .option_stress_engine import (
    OptionStressResult,
    OptionStressRun,
    OptionStressScenario,
    evaluate_option_stress_scenarios,
)

_SCENARIOS = (
    OptionStressScenario("Risk-Off", 0.01, 0.01, 0.15, 0.05),
    OptionStressScenario("Adverse (MXN Rally + US Hike)", 0.01, 0.01, -0.15, 0.05),
    OptionStressScenario("Parallel US Hike", 0.01, 0.01, 0.0, 0.0),
)


def _print_pnl(results: tuple[OptionStressResult, ...]) -> None:
    """Print strategy P&L and the put leg's Taylor attribution.

    Args:
        results: Scenario results in display order, with P&L in MXN.
    """
    print("\nStrategy P&L (MXN, full revaluation)")
    print(
        f"{'Scenario':<30} {'Bond only':>15} {'Bond + Forward':>15} {'Bond + Put':>15}"
    )
    for result in results:
        bond = result.linear.bond.full_revaluation
        hedged = result.linear.hedged.full_revaluation
        print(
            f"{result.scenario.name:<30} {bond:>z15,.2f} "
            f"{hedged:>z15,.2f} {result.bond_with_put:>z15,.2f}"
        )

    print("\nPut leg P&L (MXN)")
    print(
        f"{'Scenario':<30} {'Delta':>13} {'Gamma':>13} {'Vega':>13} {'USD rho':>13} "
        f"{'Taylor':>13} {'Full reval':>13} {'Residual':>13}"
    )
    for result in results:
        put = result.put
        print(
            f"{result.scenario.name:<30} "
            f"{put.delta_pnl:>z13,.2f} {put.gamma_pnl:>z13,.2f} "
            f"{put.vega_pnl:>z13,.2f} {put.rho_usd_pnl:>z13,.2f} "
            f"{put.taylor:>z13,.2f} {put.full_revaluation:>z13,.2f} "
            f"{put.residual:>z13,.2f}"
        )


def _save_payoff(
    run: OptionStressRun, spot: float, close_date: str, destination: Path
) -> None:
    """Save terminal FX P&L with the USD bond value frozen at its base PV.

    Args:
        run: Base hedge terms and initial put premium in MXN.
        spot: Base FX spot in MXN per USD.
        close_date: ISO date of the common valuation snapshot.
        destination: Destination PNG path.
    """
    low_spot, high_spot = 0.75 * spot, 1.25 * spot
    strike_in_range = low_spot <= run.strike <= high_spot
    terminal_spots = np.linspace(low_spot, high_spot, 501)
    if strike_in_range:
        terminal_spots = np.sort(np.append(terminal_spots, run.strike))

    bond_pnl = run.bond_pv_usd * (terminal_spots - spot)
    locked_pnl = run.bond_pv_usd * (run.strike - spot)
    forward_book_pnl = np.full_like(terminal_spots, locked_pnl)
    put_payout = run.bond_pv_usd * np.maximum(run.strike - terminal_spots, 0.0)
    put_book_pnl = bond_pnl + put_payout - run.put_premium_mxn
    put_floor = locked_pnl - run.put_premium_mxn

    million = 1_000_000.0
    put_color = "#08766b"
    figure = Figure(figsize=(10.8, 5.9), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    axis.set_title(
        f"{close_date} base close  ·  Spot {spot:.4f}  ·  Strike {run.strike:.4f}"
        f"  ·  Initial put premium {run.put_premium_mxn:,.0f} MXN",
        loc="left",
        pad=13,
        color="#40566b",
    )
    figure.suptitle(
        "FX hedge P&L at expiry", fontsize=17, fontweight="bold", color="#172e42"
    )
    axis.plot(
        terminal_spots,
        bond_pnl / million,
        label="Bond only",
        color="#65778b",
        linestyle="--",
    )
    axis.plot(
        terminal_spots,
        forward_book_pnl / million,
        label="Bond + Forward",
        color="#284764",
    )
    axis.plot(
        terminal_spots,
        put_book_pnl / million,
        label="Bond + Put",
        color=put_color,
        linewidth=2.6,
    )
    if strike_in_range:
        axis.axvline(
            run.strike, color=put_color, alpha=0.5, linestyle=":", linewidth=1.0
        )
        axis.annotate(
            f"Floor {put_floor / million:+.2f}m MXN",
            (low_spot + 0.35 * (run.strike - low_spot), put_floor / million),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=put_color,
        )
    axis.set(
        xlabel="USD/MXN spot at expiry (MXN per USD)", ylabel="Net P&L (MXN millions)"
    )
    axis.set_xlim(low_spot, high_spot)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce4ec", linewidth=0.7)
    axis.axhline(0.0, color="#a9b6c4", linewidth=0.8)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a9b6c4")
    axis.legend(loc="upper left", frameon=False)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_png = Path(staging_dir) / destination.name
        figure.savefig(staged_png, dpi=175, facecolor="white")
        staged_png.replace(destination)


def main() -> None:
    """Load the common close, print the stress tables, and save the payoff chart."""
    project_root = Path(__file__).resolve().parents[2]
    reference_dir = project_root / "data" / "reference"
    destination = project_root / "docs" / "fixed_income_option_payoff.png"
    history = load_factor_history(
        reference_dir / "us_treasury_1y_2y.csv", reference_dir / "banxico_usdmxn.csv"
    )
    close_date = str(history.dates[-1])
    quotes = (float(history.quotes[-1, 0]), float(history.quotes[-1, 1]))
    spot = float(history.fx_rates[-1])
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    run = evaluate_option_stress_scenarios(quotes, cashflows, spot, _SCENARIOS)

    print(
        f"Common close {close_date} | USD 1Y {quotes[0]:.2%} | "
        f"USD 2Y {quotes[1]:.2%} | FIX {spot:.4f} MXN/USD"
    )
    print(
        f"{run.maturity:g}Y hedge | notional {run.bond_pv_usd:,.2f} USD | "
        f"strike {run.strike:.6f} MXN/USD | base vol {run.base_volatility:.2%} | "
        f"put premium {run.put_premium_mxn:,.2f} MXN"
    )
    _print_pnl(run.results)
    _save_payoff(run, spot, close_date, destination)
    print(f"\nChart saved to {destination.relative_to(project_root)}")


if __name__ == "__main__":
    main()
