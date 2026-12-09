"""Plot factor correlation PCA and MXN risk for the two-year USD bond."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from models.fixed_income.bond import bond_cashflows

from .factor_model import (
    FACTOR_NAMES,
    FloatArray,
    bond_factor_exposures,
    correlation_pca,
    covariance_and_correlation,
    euler_variance_attribution,
    factor_changes,
    load_factor_history,
)

_RATES_COLOR = "#395d85"
_FX_COLOR = "#08776a"
_TEXT_COLOR = "#172e42"


def _plot_pca(axis: Axes, explained: FloatArray) -> None:
    """Plot the fractions of variance explained by the three components.

    Args:
        axis: Left panel of the report.
        explained: Explained variance fractions in descending order.
    """
    bars = axis.bar(
        ("PC1", "PC2", "PC3"), explained.tolist(), width=0.55, color=_RATES_COLOR
    )
    axis.bar_label(
        bars,
        labels=[f"{share:.2%}" for share in explained],
        padding=5,
        fontweight="semibold",
        color=_TEXT_COLOR,
    )
    axis.set_title(
        "PCA on Factor Correlations", loc="left", pad=12, fontweight="semibold"
    )
    axis.set_ylabel("Explained variance")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_ylim(0.0, 1.20 * float(explained.max()))


def _plot_attribution(axis: Axes, shares: FloatArray) -> None:
    """Plot signed Euler shares of daily MXN P&L variance.

    Args:
        axis: Right panel of the report.
        shares: Variance shares in dq1, dq2, r_fx order.
    """
    bars = axis.barh(
        FACTOR_NAMES,
        shares.tolist(),
        height=0.55,
        color=(_RATES_COLOR, _RATES_COLOR, _FX_COLOR),
    )
    axis.bar_label(
        bars,
        labels=[f"{share:.2%}" for share in shares],
        padding=5,
        fontweight="semibold",
        color=_TEXT_COLOR,
    )
    axis.invert_yaxis()
    axis.axvline(0.0, color="#8091a3", linewidth=0.8)
    axis.margins(x=0.20)
    axis.set_title(
        "MXN P&L Variance Attribution", loc="left", pad=12, fontweight="semibold"
    )
    rates_share = shares[0] + shares[1]
    axis.set_xlabel(
        f"Share of daily variance\nRates {rates_share:.0%}  ·  FX {shares[2]:.0%}"
    )
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))


def _save_chart(explained: FloatArray, shares: FloatArray, destination: Path) -> None:
    """Render both panels with Agg and atomically save the PNG.

    Args:
        explained: Explained variance fractions for PC1 through PC3.
        shares: Signed variance shares for the three market factors.
        destination: Path of the report PNG.
    """
    figure = Figure(figsize=(11.5, 4.7))
    FigureCanvasAgg(figure)
    figure.set_layout_engine("constrained", w_pad=0.15, h_pad=0.10, wspace=0.08)
    figure.suptitle("Two-Year USD Bond Valued in MXN", fontsize=16, color=_TEXT_COLOR)
    pca_axis = figure.add_subplot(1, 2, 1)
    attribution_axis = figure.add_subplot(1, 2, 2)
    _plot_pca(pca_axis, explained)
    _plot_attribution(attribution_axis, shares)

    pca_axis.grid(axis="y", color="#dce4ec", linewidth=0.8)
    attribution_axis.grid(axis="x", color="#dce4ec", linewidth=0.8)
    for axis in (pca_axis, attribution_axis):
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#a9b6c4")
        axis.tick_params(axis="both", color="#a9b6c4", labelcolor=_TEXT_COLOR)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_png = Path(staging_dir) / destination.name
        figure.savefig(staged_png, dpi=175, facecolor="white")
        staged_png.replace(destination)


def main() -> None:
    """Run the historical factor model and save the report figure.

    Raises:
        ValueError: If total P&L variance cannot support percentage attribution.
    """
    project_root = Path(__file__).resolve().parents[2]
    reference_dir = project_root / "data" / "reference"
    destination = project_root / "docs" / "fixed_income_factor_risk.png"

    history = load_factor_history(
        reference_dir / "us_treasury_1y_2y.csv", reference_dir / "banxico_usdmxn.csv"
    )
    changes = factor_changes(history.quotes, history.fx_rates)
    covariance, correlation = covariance_and_correlation(changes)
    _, _, explained = correlation_pca(correlation)

    quotes = float(history.quotes[-1, 0]), float(history.quotes[-1, 1])
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    exposures = bond_factor_exposures(quotes, cashflows, float(history.fx_rates[-1]))
    contributions, variance = euler_variance_attribution(exposures, covariance)
    if not isfinite(variance) or variance <= 0.0:
        raise ValueError("total P&L variance must be finite and positive")

    _save_chart(explained, contributions / variance, destination)
    print(f"Chart: {destination.relative_to(project_root)}")


if __name__ == "__main__":
    main()
