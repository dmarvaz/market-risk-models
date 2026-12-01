"""Verify fixed-income historical VaR timing, exceptions, and data validation."""

from io import StringIO

import numpy as np
import pytest
from numpy.typing import NDArray

from models.backtesting.model import christoffersen_test, kupiec_test
from models.fixed_income import backtesting_engine
from models.fixed_income.backtesting_engine import run_fixed_income_backtest
from models.fixed_income.bond import bond_cashflows
from models.fixed_income.data_ingestion import QuoteHistory, load_quote_history
from models.fixed_income.pnl import full_revaluation_pnl

_SHOCK_INDEX = 251
_SMALL_SHOCK = 0.001
_EXTREME_SHOCK = 0.10
_CSV_HEADER = "date,q1,q2\n"


def _quote_csv(closes: int, *, inject_shock: bool = False) -> StringIO:
    """Build chronological quotes with three positive estimation shocks.

    Args:
        closes: Number of consecutive weekday closes in the CSV.
        inject_shock: Whether to raise q2 permanently at the first forecast date.

    Returns:
        In-memory CSV positioned at its header.
    """
    dates = np.busday_offset(np.full(closes, "2024-01-02", dtype="datetime64[D]"), np.arange(closes))
    shocks = {1: _SMALL_SHOCK, 125: 2 * _SMALL_SHOCK, 250: 3 * _SMALL_SHOCK}
    if inject_shock:
        shocks[_SHOCK_INDEX] = _EXTREME_SHOCK

    rows = [_CSV_HEADER]
    q2 = 0.06
    for index, session_date in enumerate(dates):
        q2 += shocks.get(index, 0.0)
        rows.append(f"{session_date},0.05,{q2:.6f}\n")
    return StringIO("".join(rows))


def _closed_form_loss(q2: float, shock: float) -> float:
    """Calculate the coupon bond's exact loss under a pure q2 shock.

    Args:
        q2: Two-year par quote of the base curve, with q1 fixed at 5%.
        shock: Additive decimal rate shock to q2.

    Returns:
        Present value before the shock minus present value after the shock.
    """
    return 1_050_000.0 * (1.0 + 1.0 / 1.05) * shock / ((1.0 + q2) * (1.0 + q2 + shock))


@pytest.fixture(scope="module")
def histories() -> tuple[QuoteHistory, QuoteHistory]:
    """Return matched quote histories with and without the extreme shock."""
    with _quote_csv(501) as base, _quote_csv(501, inject_shock=True) as stressed:
        return load_quote_history(base), load_quote_history(stressed)


@pytest.fixture(scope="module")
def cashflows() -> tuple[float, float]:
    """Return the one-year and two-year payments of the reference coupon bond."""
    return bond_cashflows(1_000_000.0, 0.05)


def test_oos_window_and_asof(
    histories: tuple[QuoteHistory, QuoteHistory],
    cashflows: tuple[float, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check exact shock boundaries and revaluation at the previous close.

    Args:
        histories: Base and stressed histories with the same evaluation dates.
        cashflows: Fixed cashflows of the reference bond.
        monkeypatch: Pytest fixture used to observe the first two pricing calls.
    """
    _, history = histories
    bases_used: list[tuple[float, float]] = []
    shocks_used: list[NDArray[np.float64]] = []

    def capture_repricing(
        quotes: tuple[float, float],
        position: tuple[float, float],
        shocks: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Record the first two calibration inputs and delegate repricing.

        Args:
            quotes: Previous-close market rates.
            position: Cashflows supplied to the pricer.
            shocks: Two-dimensional scenario matrix for a single forecast date.

        Returns:
            Full-revaluation P&L for each row in shocks.
        """
        if len(shocks_used) < 2:
            bases_used.append(quotes)
            shocks_used.append(shocks.copy())
        return full_revaluation_pnl(quotes, position, shocks)

    monkeypatch.setattr(backtesting_engine, "full_revaluation_pnl", capture_repricing)
    result = run_fixed_income_backtest(history, cashflows)
    dates, quotes = history.dates, history.quotes

    assert len(result.dates) == 250
    assert np.array_equal(result.dates, dates[251:])
    assert np.array_equal(result.as_of_dates, dates[250:-1])
    assert np.array_equal(result.window_start_dates, dates[1:-250])
    assert np.array_equal(bases_used[0], quotes[250])
    assert np.array_equal(shocks_used[0], np.diff(quotes[:251], axis=0))
    assert np.array_equal(shocks_used[1], np.diff(quotes[1:252], axis=0))
    expected_var = _closed_form_loss(0.066, _SMALL_SHOCK)
    assert result.var[0] == pytest.approx(expected_var, rel=0.0, abs=1e-8)


def test_extreme_shock_creates_one_exception(
    histories: tuple[QuoteHistory, QuoteHistory],
    cashflows: tuple[float, float],
) -> None:
    """Check forecast invariance and a single exception after the shock.

    Args:
        histories: Base and stressed histories with the same evaluation dates.
        cashflows: Fixed cashflows of the reference bond.
    """
    base_history, stressed_history = histories
    base = run_fixed_income_backtest(base_history, cashflows)
    stressed = run_fixed_income_backtest(stressed_history, cashflows)

    assert stressed.var[0] == base.var[0]
    assert stressed.es[0] == base.es[0]
    next_var = _closed_form_loss(0.166, 2 * _SMALL_SHOCK)
    assert stressed.var[1] == pytest.approx(next_var, rel=0.0, abs=1e-8)

    expected_loss = _closed_form_loss(0.066, _EXTREME_SHOCK)
    assert stressed.realized_pnl[0] == pytest.approx(-expected_loss, rel=0.0, abs=1e-8)
    assert stressed.losses[0] == -stressed.realized_pnl[0]
    assert np.array_equal(stressed.exceptions, stressed.losses > stressed.var)
    shock_date = stressed_history.dates[_SHOCK_INDEX : _SHOCK_INDEX + 1]
    assert np.array_equal(stressed.dates[stressed.exceptions], shock_date)
    assert stressed.exception_count == stressed.basel_exception_count == 1
    assert stressed.traffic_light == "green"
    assert stressed.kupiec == kupiec_test(stressed.exceptions, confidence=0.99)
    assert stressed.christoffersen == christoffersen_test(stressed.exceptions)

    assert base.losses[1] == base.var[1] == 0.0
    assert base.exception_count == 0


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("2024-01-02,NaN,0.06\n", "rates must be finite"),
        ("2024-01-02,0.05,inf\n", "rates must be finite"),
        (
            "2024-01-03,0.05,0.06\n2024-01-02,0.05,0.06\n",
            "dates must be strictly increasing",
        ),
        ("2024-01-02,0.05,0.06\n2024-01-02,0.05,0.06\n", "duplicate date"),
        ("2024-01-02,0.05,\n", "missing value"),
    ],
)
def test_rejects_invalid_csv(rows: str, message: str) -> None:
    """Reject non-finite rates, invalid date order, and missing fields.

    Args:
        rows: Invalid body of a CSV with a valid header.
        message: Expected fragment of the validation error.
    """
    with StringIO(_CSV_HEADER + rows) as source, pytest.raises(ValueError, match=message):
        load_quote_history(source)


def test_requires_at_least_254_closes(cashflows: tuple[float, float]) -> None:
    """Reject histories with fewer than three evaluable outcomes.

    Args:
        cashflows: Fixed cashflows of the reference bond.
    """
    with _quote_csv(253) as source:
        history = load_quote_history(source)
    with pytest.raises(ValueError, match="at least 254 closes"):
        run_fixed_income_backtest(history, cashflows)
