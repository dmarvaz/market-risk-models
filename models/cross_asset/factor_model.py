"""Measure Treasury curve and USD/MXN factor risk for a USD bond valued in MXN."""

import csv
from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from models.fixed_income.bond import bond_cashflows, price_bond
from models.fixed_income.curve import bootstrap_curve
from models.fixed_income.data_ingestion import load_quote_history
from models.fixed_income.sensitivities import quote_sensitivities

FloatArray = NDArray[np.float64]
FACTOR_NAMES = ("dq1", "dq2", "r_fx")
_FACTOR_COUNT = len(FACTOR_NAMES)


@dataclass(frozen=True, eq=False)
class FactorHistory:
    """Store market levels aligned on common observation dates.

    Attributes:
        dates: Common session dates in ascending order, shape (N,).
        quotes: Decimal Treasury yields in 1Y and 2Y order, shape (N, 2).
        fx_rates: Banxico FIX in MXN per USD, shape (N,).
    """

    dates: NDArray[np.datetime64]
    quotes: FloatArray
    fx_rates: FloatArray


def _read_fx_history(stream: TextIO) -> dict[date, float]:
    """Read validated FIX observations from an open reference CSV.

    Args:
        stream: Text stream positioned at the CSV header.

    Returns:
        FIX rates in MXN per USD keyed by observation date.

    Raises:
        ValueError: If the header, date, or rate is invalid or a date is duplicated.
    """
    reader = csv.reader(stream, strict=True)
    rates: dict[date, float] = {}
    try:
        if next(reader, []) != ["date", "fx_rate"]:
            raise ValueError("FIX CSV must have the header date,fx_rate")
        for row in reader:
            line = reader.line_num
            if len(row) != 2:
                raise ValueError(f"wrong number of fields at FIX CSV line {line}")
            raw_date, raw_rate = (field.strip() for field in row)
            try:
                day, rate = date.fromisoformat(raw_date), float(raw_rate)
            except ValueError as error:
                raise ValueError(
                    f"invalid date or rate at FIX CSV line {line}"
                ) from error
            if day.isoformat() != raw_date or not isfinite(rate) or rate <= 0.0:
                raise ValueError(f"invalid date or rate at FIX CSV line {line}")
            if day in rates:
                raise ValueError(f"duplicate FIX observation on {day}")
            rates[day] = rate
    except csv.Error as error:
        raise ValueError(f"malformed FIX CSV at line {reader.line_num}") from error
    return rates


def load_factor_history(
    treasury_source: str | Path | TextIO, fx_source: str | Path | TextIO
) -> FactorHistory:
    """Inner join Treasury yields and Banxico FIX on observation dates.

    Args:
        treasury_source: CSV path or text stream with date, q1, and q2 columns.
        fx_source: CSV path or text stream with date and fx_rate columns.

    Returns:
        Treasury yields and FIX levels on the sorted intersection of dates.

    Raises:
        ValueError: If an input is invalid or the histories have no common dates.
        OSError: If either source cannot be read.
    """
    treasury = load_quote_history(treasury_source)
    if isinstance(fx_source, (str, Path)):
        with Path(fx_source).open(encoding="utf-8-sig", newline="") as stream:
            fx_by_date = _read_fx_history(stream)
    else:
        fx_by_date = _read_fx_history(fx_source)

    fx_dates = np.array(list(fx_by_date), dtype="datetime64[D]")
    fx_rates = np.array(list(fx_by_date.values()), dtype=np.float64)
    dates, treasury_indices, fx_indices = np.intersect1d(
        treasury.dates, fx_dates, assume_unique=True, return_indices=True
    )
    if dates.size == 0:
        raise ValueError("Treasury and FIX histories have no common observation dates")
    return FactorHistory(dates, treasury.quotes[treasury_indices], fx_rates[fx_indices])


def factor_changes(quotes: FloatArray, fx_rates: FloatArray) -> FloatArray:
    """Compute changes between consecutive common market observations.

    Args:
        quotes: Aligned decimal Treasury yields, shape (N, 2).
        fx_rates: Aligned FIX levels in MXN per USD, shape (N,).

    Returns:
        Columns dq1, dq2, and r_fx with shape (N - 1, 3). Yields are
        differenced in rate units and FX is differenced in natural logs.

    Raises:
        ValueError: If levels are misaligned, insufficient, or invalid.
    """
    if fx_rates.ndim != 1 or quotes.shape != (fx_rates.size, 2) or fx_rates.size < 2:
        raise ValueError(
            "at least two aligned observations of all three levels are required"
        )
    if not np.isfinite(quotes).all():
        raise ValueError("Treasury yields must be finite")
    if not np.isfinite(fx_rates).all() or np.any(fx_rates <= 0.0):
        raise ValueError("FIX levels must be finite and positive")
    return np.column_stack((np.diff(quotes, axis=0), np.diff(np.log(fx_rates))))


def covariance_and_correlation(changes: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Estimate sample covariance and correlation of the three factors.

    Args:
        changes: Rows of aligned changes in dq1, dq2, r_fx order.

    Returns:
        Sample covariance with N - 1 normalization and the corresponding
        Pearson correlation, both with shape (3, 3).

    Raises:
        ValueError: If there are fewer than two finite changes or a factor
            has zero sample variance.
    """
    if changes.ndim != 2 or changes.shape[1] != _FACTOR_COUNT or len(changes) < 2:
        raise ValueError("at least two observations of all three changes are required")
    if not np.isfinite(changes).all():
        raise ValueError("factor changes must be finite")
    if np.any(np.all(changes == changes[0], axis=0)):
        raise ValueError("correlation requires positive variance for each factor")

    covariance = np.cov(changes, rowvar=False, ddof=1, dtype=np.float64)
    variances = np.diag(covariance)
    if np.any(variances <= 0.0) or not np.isfinite(covariance).all():
        raise ValueError(
            "correlation requires finite covariance and positive variances"
        )
    stddev = np.sqrt(variances)
    correlation = covariance / np.outer(stddev, stddev)
    np.fill_diagonal(correlation, 1.0)
    return covariance, correlation


def correlation_pca(
    correlation: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Decompose the factor correlation matrix into principal components.

    Args:
        correlation: Symmetric correlation matrix in dq1, dq2, r_fx order.

    Returns:
        Eigenvalues in descending order, corresponding eigenvectors as columns,
        and fractions of total variance explained in the same order.

    Raises:
        ValueError: If correlation is invalid.
    """
    if (
        correlation.shape != (_FACTOR_COUNT, _FACTOR_COUNT)
        or not np.isfinite(correlation).all()
        or not np.allclose(correlation, correlation.T)
        or not np.allclose(np.diag(correlation), 1.0)
    ):
        raise ValueError("expected a finite, symmetric three-factor correlation matrix")

    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    eigenvalues = eigenvalues[::-1]
    if eigenvalues[-1] < -1e-12:
        raise ValueError("correlation must be positive semidefinite")
    explained = np.maximum(eigenvalues, 0.0)
    return eigenvalues, eigenvectors[:, ::-1], explained / explained.sum()


def bond_factor_exposures(
    quotes: tuple[float, float], cashflows: tuple[float, float], fx_rate: float
) -> FloatArray:
    """Calculate signed first-order exposures of a USD bond valued in MXN.

    Args:
        quotes: Base Treasury yields as decimal rates, in 1Y and 2Y order.
        cashflows: USD bond payments at years 1 and 2.
        fx_rate: Base FIX in MXN per USD.

    Returns:
        Rate exposures in MXN per unit of decimal rate and the FX exposure
        in MXN per unit of log USD/MXN. The rate exposures use the engine's
        quote gradients. The log FX exposure equals the bond PV in MXN.

    Raises:
        ValueError: If the FIX level or underlying bond inputs are invalid.
    """
    if not isfinite(fx_rate) or fx_rate <= 0.0:
        raise ValueError("FIX must be finite and positive")

    pv_usd = price_bond(cashflows, bootstrap_curve(*quotes))
    rate_gradient_usd = quote_sensitivities(quotes, cashflows).gradient
    return np.concatenate((rate_gradient_usd, [pv_usd])) * fx_rate


def euler_variance_attribution(
    exposures: FloatArray, covariance: FloatArray
) -> tuple[FloatArray, float]:
    """Attribute daily linearized P&L variance to the three market factors.

    Args:
        exposures: Signed MXN sensitivities in dq1, dq2, r_fx order, shape (3,).
        covariance: Sample covariance of factor changes, shape (3, 3).

    Returns:
        Signed contributions b_i * (Σ b)_i and total variance bᵀ Σ b, in MXN².

    Raises:
        ValueError: If the inputs have incompatible shapes or nonfinite values.
    """
    if exposures.shape != (_FACTOR_COUNT,) or covariance.shape != (
        _FACTOR_COUNT,
        _FACTOR_COUNT,
    ):
        raise ValueError("expected three exposures and a 3 by 3 covariance matrix")
    if not np.isfinite(exposures).all() or not np.isfinite(covariance).all():
        raise ValueError("exposures and covariance must be finite")

    covariance_with_pnl = covariance @ exposures
    return exposures * covariance_with_pnl, float(exposures @ covariance_with_pnl)


def main() -> None:
    """Print the PCA and MXN risk attribution at the last common observation."""
    reference_dir = Path(__file__).resolve().parents[2] / "data" / "reference"
    history = load_factor_history(
        reference_dir / "us_treasury_1y_2y.csv", reference_dir / "banxico_usdmxn.csv"
    )
    changes = factor_changes(history.quotes, history.fx_rates)
    covariance, correlation = covariance_and_correlation(changes)
    eigenvalues, eigenvectors, explained = correlation_pca(correlation)

    quotes = (float(history.quotes[-1, 0]), float(history.quotes[-1, 1]))
    cashflows = bond_cashflows(1_000_000.0, 0.05)
    spot = float(history.fx_rates[-1])
    exposures = bond_factor_exposures(quotes, cashflows, spot)
    contributions, variance = euler_variance_attribution(exposures, covariance)

    print(
        f"Common sample: {history.dates[0]} to {history.dates[-1]} "
        f"({len(changes):,} changes)"
    )
    print(f"USD bond PV: {exposures[2]:,.2f} MXN at FIX {spot:.4f} MXN per USD")
    print("\nPCA on factor correlations")
    print(
        f"{'PC':<5} {'Eigenvalue':>12} {'Explained':>12} "
        f"{'dq1':>10} {'dq2':>10} {'r_fx':>10}"
    )
    components = zip(eigenvalues, explained, eigenvectors.T, strict=True)
    for index, (eigenvalue, share, vector) in enumerate(components, start=1):
        print(
            f"{index:<5} {eigenvalue:>12.6f} {share:>12.2%} "
            f"{vector[0]:>10.5f} {vector[1]:>10.5f} {vector[2]:>10.5f}"
        )

    print("\nDaily linearized P&L variance by factor")
    print(f"{'Factor':<7} {'Exposure (MXN/unit)':>23} {'Contribution (MXN²)':>23}")
    for factor, exposure, contribution in zip(
        FACTOR_NAMES, exposures, contributions, strict=True
    ):
        print(f"{factor:<7} {exposure:>23,.2f} {contribution:>23,.2f}")
    print(f"Total variance: {variance:,.2f} MXN²")
    print(f"Daily volatility: {np.sqrt(variance):,.2f} MXN")


if __name__ == "__main__":
    main()
