"""Backtest rolling one-day historical VaR for a frozen fixed-income position."""

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from models.backtesting.model import backtest_var
from models.expected_shortfall.model import empirical_var_es

from .bond import price_bond
from .curve import bootstrap_curve
from .data_ingestion import QuoteHistory
from .pnl import full_revaluation_pnl

_ESTIMATION_WINDOW = 250
_BASEL_OBSERVATIONS = 250
_CONFIDENCE = 0.99

TrafficLight = Literal["green", "yellow", "red"]


@dataclass(frozen=True, eq=False)
class FixedIncomeBacktestResult:
    """Store forecasts, observed outcomes, and VaR diagnostics.

    Attributes:
        dates: Evaluated session dates in chronological order.
        as_of_dates: Session dates of the curves used to revalue the scenarios.
        window_start_dates: End dates of the oldest shocks in the windows.
        var: One-day 99% VaR estimates, in the position's currency.
        es: One-day 99% expected shortfall estimates, in the same currency.
        realized_pnl: Hypothetical P&L from the observed close-to-close moves.
        losses: Negative of realized_pnl.
        exceptions: Indicators for realized losses strictly greater than VaR.
        exception_count: Number of exceptions over all evaluated dates.
        kupiec: Unconditional coverage test over all evaluated dates.
        christoffersen: Independence test over all evaluated dates.
        basel_exception_count: Exceptions over the latest 250 evaluated dates,
            or None when fewer than 250 dates are available.
        traffic_light: Zone for basel_exception_count, or None when unavailable.
    """

    dates: NDArray[np.datetime64]
    as_of_dates: NDArray[np.datetime64]
    window_start_dates: NDArray[np.datetime64]
    var: NDArray[np.float64]
    es: NDArray[np.float64]
    realized_pnl: NDArray[np.float64]
    losses: NDArray[np.float64]
    exceptions: NDArray[np.bool_]
    exception_count: int
    kupiec: dict[str, float]
    christoffersen: dict[str, float]
    basel_exception_count: int | None
    traffic_light: TrafficLight | None


def run_fixed_income_backtest(
    history: QuoteHistory,
    cashflows: tuple[float, float],
) -> FixedIncomeBacktestResult:
    """Run a chronological out-of-sample VaR backtest with 250 daily shocks.

    Args:
        history: Validated historical market closes in session order.
        cashflows: Frozen one-year and two-year cashflows of the position.

    Returns:
        Date-aligned forecasts, hypothetical P&L, and coverage diagnostics.

    Raises:
        ValueError: If fewer than 254 closes are available or the inputs fail
            repricing or yield non-finite P&L.
    """
    dates, quotes = history.dates, history.quotes
    first_forecast = _ESTIMATION_WINDOW + 1
    minimum_closes = first_forecast + 3
    if dates.size < minimum_closes:
        raise ValueError(
            f"at least {minimum_closes} closes are required for backtesting"
        )

    daily_shocks = np.diff(quotes, axis=0)
    forecast_count = dates.size - first_forecast
    var = np.empty(forecast_count, dtype=np.float64)
    es = np.empty_like(var)

    for index, day in enumerate(range(first_forecast, dates.size)):
        as_of = day - 1
        q1, q2 = quotes[as_of]
        # Shock row j ends at close j + 1. The last sampled shock ends at as_of.
        historical_shocks = daily_shocks[as_of - _ESTIMATION_WINDOW : as_of]
        scenario_pnl = full_revaluation_pnl(
            (float(q1), float(q2)), cashflows, historical_shocks
        )
        var[index], es[index] = empirical_var_es(-scenario_pnl, _CONFIDENCE)

    close_pvs = np.fromiter(
        (
            price_bond(cashflows, bootstrap_curve(float(q1), float(q2)))
            for q1, q2 in quotes[first_forecast - 1 :]
        ),
        dtype=np.float64,
        count=forecast_count + 1,
    )
    realized_pnl = np.diff(close_pvs)
    if not np.isfinite(realized_pnl).all():
        raise ValueError("realized P&L must be finite")

    losses = -realized_pnl
    diagnostics = backtest_var(losses, var, confidence=_CONFIDENCE)
    basel_exception_count: int | None = None
    traffic_light: TrafficLight | None = None
    if forecast_count >= _BASEL_OBSERVATIONS:
        basel_diagnostics = diagnostics
        if forecast_count > _BASEL_OBSERVATIONS:
            basel_diagnostics = backtest_var(
                losses[-_BASEL_OBSERVATIONS:],
                var[-_BASEL_OBSERVATIONS:],
                confidence=_CONFIDENCE,
            )
        basel_exception_count = cast(int, basel_diagnostics["exception_count"])
        traffic_light = cast(TrafficLight, basel_diagnostics["traffic_light"])

    return FixedIncomeBacktestResult(
        dates=dates[first_forecast:],
        as_of_dates=dates[first_forecast - 1 : -1],
        window_start_dates=dates[1:-_ESTIMATION_WINDOW],
        var=var,
        es=es,
        realized_pnl=realized_pnl,
        losses=losses,
        exceptions=cast(NDArray[np.bool_], diagnostics["exceptions"]),
        exception_count=cast(int, diagnostics["exception_count"]),
        kupiec=cast(dict[str, float], diagnostics["kupiec"]),
        christoffersen=cast(dict[str, float], diagnostics["christoffersen"]),
        basel_exception_count=basel_exception_count,
        traffic_light=traffic_light,
    )

