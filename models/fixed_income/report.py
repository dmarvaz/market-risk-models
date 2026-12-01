"""Generate the fixed-income hedge what-if report and save its charts."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from numpy.typing import NDArray

from models.expected_shortfall.model import empirical_var_es

from .bond import bond_cashflows, price_bond
from .curve import bootstrap_curve
from .pnl import full_revaluation_pnl
from .portfolio import (
    PortfolioLeg,
    full_revaluation_pnl_by_leg,
    portfolio_var_es,
    size_parallel_dv01_hedge,
)
from .scenarios import generate_quote_shocks
from .sensitivities import quote_sensitivities

FloatArray = NDArray[np.float64]
CONFIDENCE = 0.99
SCENARIO_COUNT = 20_000
SCENARIO_SEED = 2026
STRESS_BP = (-25, 25)
BASE_LABEL = "Bono Base"
COVERED_LABEL = "Mesa Cubierta"


@dataclass(frozen=True)
class _SummaryRow:
    """Metrics for a position or the aggregate desk.

    Attributes:
        label: Name displayed in the summary table.
        notional: Signed face amount.
        pv: Signed present value before shocks.
        dv01: Signed parallel quote DV01.
        var: Empirical value at risk.
        es: Empirical expected shortfall.
        component_es: Contribution to the aggregate desk's expected shortfall.
    """

    label: str
    notional: float
    pv: float
    dv01: float
    var: float
    es: float
    component_es: float


def _print_summary(rows: tuple[_SummaryRow, ...]) -> None:
    """Print the position and desk metrics as an aligned console table.

    Args:
        rows: Position rows followed by the aggregate desk row.
    """
    confidence = f"{CONFIDENCE:.0%}"
    header = (
        f"{'Pata':<13} | {'Nominal':>15} | {'PV Base':>15} | {'DV01 Paralelo':>14} | "
        f"{f'VaR {confidence}':>11} | {f'ES {confidence}':>11} | {'Component ES':>13}"
    )
    print("What-If de Cobertura")
    print(
        f"{SCENARIO_COUNT:,} escenarios · {confidence} de confianza "
        f"· semilla {SCENARIO_SEED}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.label:<13} | {row.notional:>15,.2f} | {row.pv:>15,.2f} | "
            f"{row.dv01:>z14,.2f} | {row.var:>11,.2f} | {row.es:>11,.3f} | "
            f"{row.component_es:>13,.3f}"
        )
    print("VaR y ES por pata son individuales. Component ES usa la cola de la mesa.")


def _save_chart(
    losses: tuple[FloatArray, FloatArray],
    risk_rows: tuple[_SummaryRow, _SummaryRow],
    stress_pnl: tuple[float, float],
    stress_label: str,
    output_path: Path,
) -> None:
    """Save comparable loss histograms and a slope-stress P&L chart.

    Args:
        losses: Scenario losses for the base bond and the covered desk.
        risk_rows: Summary rows for those same two exposures.
        stress_pnl: Base bond and covered desk P&L for the slope shock.
        stress_label: Shock in basis points for the panel title.
        output_path: PNG destination.
    """
    matplotlib.use("Agg")
    figure = Figure(figsize=(13.4, 5.4), layout="constrained")
    grid = figure.add_gridspec(1, 2, width_ratios=(1.6, 1.0))
    loss_axis = figure.add_subplot(grid[0, 0])
    stress_axis = figure.add_subplot(grid[0, 1])
    ink = "#172B45"
    colors = ("#28557E", "#087F73")
    labels = (BASE_LABEL, COVERED_LABEL)
    figure.suptitle("What-If de Cobertura", fontsize=18, fontweight="bold", color=ink)

    for axis in (loss_axis, stress_axis):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["bottom"].set_color("#B4C1CD")
        axis.spines["left"].set_color("#B4C1CD")
        axis.tick_params(colors=ink, labelsize=9)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E2EAF1", linewidth=0.8)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    confidence = f"{CONFIDENCE:.0%}"
    bin_edges = np.histogram_bin_edges(np.concatenate(losses), bins=56)
    for samples, row, label, color in zip(
        losses, risk_rows, labels, colors, strict=True
    ):
        counts, _ = np.histogram(samples, bins=bin_edges)
        loss_axis.stairs(
            counts,
            bin_edges,
            fill=True,
            facecolor=to_rgba(color, 0.19),
            edgecolor=color,
            linewidth=1.3,
            label=label,
        )
        loss_axis.axvline(
            row.var,
            color=color,
            ls="--",
            lw=1.55,
            label=f"{label} · VaR {confidence} · {row.var:,.2f}",
        )
        loss_axis.axvline(
            row.es,
            color=color,
            ls=":",
            lw=1.95,
            label=f"{label} · ES {confidence} · {row.es:,.2f}",
        )

    loss_axis.set_title(
        "Distribución de pérdidas", loc="left", fontweight="bold", color=ink
    )
    loss_axis.set_xlabel("Pérdida (−P&L)", color=ink)
    loss_axis.set_ylabel("Escenarios", color=ink)
    loss_axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    loss_axis.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=ink)

    bars = stress_axis.bar(labels, stress_pnl, width=0.50, color=colors, zorder=3)
    stress_axis.axhline(0.0, color=ink, linewidth=0.9, zorder=4)
    stress_axis.bar_label(
        bars,
        labels=[f"{value:,.2f}" for value in stress_pnl],
        padding=5,
        fontsize=10,
        fontweight="bold",
        color=ink,
    )
    low = min(0.0, *stress_pnl)
    high = max(0.0, *stress_pnl)
    padding = max((high - low) * 0.14, 1.0)
    stress_axis.set_ylim(low - padding, high + 0.4 * padding)
    stress_axis.set_title(
        f"Stress de pendiente {stress_label}", loc="left", fontweight="bold", color=ink
    )
    stress_axis.set_ylabel("P&L", color=ink)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as staging_dir:
        staged_path = Path(staging_dir) / output_path.name
        figure.savefig(staged_path, dpi=180, facecolor="white")
        staged_path.replace(output_path)


def main() -> None:
    """Run the synthetic hedge what-if and write the management report."""
    quotes = (0.05, 0.06)
    quote_array = np.asarray(quotes, dtype=np.float64)
    discount_factors = bootstrap_curve(*quotes)
    base_notional = 1_000_000.0
    bump_bp = 1.0
    base_leg = PortfolioLeg(bond_cashflows(base_notional, 0.05), 1.0)
    hedge_unit_cashflows = (1.05, 0.0)
    hedge_notional = size_parallel_dv01_hedge(
        quote_array, base_leg, hedge_unit_cashflows, bump_bp
    )
    hedge_leg = PortfolioLeg(hedge_unit_cashflows, hedge_notional)
    legs = (base_leg, hedge_leg)

    covariance = np.array([[4e-8, 3e-8], [3e-8, 9e-8]], dtype=np.float64)
    shocks = generate_quote_shocks(covariance, SCENARIO_COUNT, SCENARIO_SEED)
    pnl_by_leg = full_revaluation_pnl_by_leg(quote_array, legs, shocks)
    desk_risk = portfolio_var_es(pnl_by_leg, CONFIDENCE)
    losses_by_leg = -pnl_by_leg
    desk_losses = losses_by_leg.sum(axis=1)

    position_rows: list[_SummaryRow] = []
    positions = (
        (BASE_LABEL, base_notional, base_leg),
        ("Cobertura", hedge_notional, hedge_leg),
    )
    for index, (label, notional, leg) in enumerate(positions):
        var, es = empirical_var_es(losses_by_leg[:, index], CONFIDENCE)
        dv01 = quote_sensitivities(quotes, leg.cashflows, bump_bp).dv01_parallel
        position_rows.append(
            _SummaryRow(
                label=label,
                notional=notional,
                pv=leg.multiplier * price_bond(leg.cashflows, discount_factors),
                dv01=leg.multiplier * dv01,
                var=var,
                es=es,
                component_es=float(desk_risk.component_es[index]),
            )
        )

    base_row, hedge_row = position_rows
    desk_row = _SummaryRow(
        label="Total Mesa",
        notional=base_row.notional + hedge_row.notional,
        pv=base_row.pv + hedge_row.pv,
        dv01=base_row.dv01 + hedge_row.dv01,
        var=desk_risk.var,
        es=desk_risk.es,
        component_es=float(desk_risk.component_es.sum()),
    )
    _print_summary((base_row, hedge_row, desk_row))

    stress_shock = np.array([STRESS_BP], dtype=np.float64) * 1e-4
    stress_base, stress_hedge = (
        leg.multiplier
        * float(full_revaluation_pnl(quotes, leg.cashflows, stress_shock)[0])
        for leg in legs
    )
    stress_total = stress_base + stress_hedge
    stress_label = f"({STRESS_BP[0]:+d}, {STRESS_BP[1]:+d}) pb"
    print(f"\nStress de pendiente {stress_label}")
    print(f"{BASE_LABEL:<15}  P&L {stress_base:>12,.2f}")
    print(f"{COVERED_LABEL:<15}  P&L {stress_total:>12,.2f}")

    project_root = Path(__file__).resolve().parents[2]
    relative_path = Path("docs") / "fixed_income_what_if.png"
    _save_chart(
        (losses_by_leg[:, 0], desk_losses),
        (base_row, desk_row),
        (stress_base, stress_total),
        stress_label,
        project_root / relative_path,
    )
    print(f"\nGráfico guardado en {relative_path.as_posix()}")


if __name__ == "__main__":
    main()
