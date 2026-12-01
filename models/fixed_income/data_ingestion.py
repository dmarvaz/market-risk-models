"""Load and validate historical quotes for the two-node discount curve."""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class QuoteHistory:
    """Store chronological daily market quotes as read-only arrays.

    Attributes:
        dates: Session dates with day precision and shape (N,).
        quotes: Decimal rates with shape (N, 2), in q1, q2 column order.
    """

    dates: NDArray[np.datetime64]
    quotes: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Copy and validate the dates and quotes supplied at construction.

        Raises:
            ValueError: If the shapes, calendar dates, order, or rates are invalid.
        """
        dates = np.array(self.dates, dtype="datetime64[D]", copy=True)
        quotes = np.array(self.quotes, dtype=np.float64, copy=True)
        if dates.ndim != 1:
            raise ValueError("dates must be a one-dimensional array")
        if quotes.shape != (dates.size, 2):
            raise ValueError("quotes must have shape (len(dates), 2)")
        if np.isnat(dates).any():
            raise ValueError("dates must be valid calendar dates")
        if not np.isfinite(quotes).all():
            raise ValueError("rates must be finite")
        if np.any(dates[1:] <= dates[:-1]):
            if np.unique(dates).size != dates.size:
                raise ValueError("duplicate date in quote history")
            raise ValueError("dates must be strictly increasing")

        dates.setflags(write=False)
        quotes.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "quotes", quotes)


def load_quote_history(source: str | Path | TextIO) -> QuoteHistory:
    """Load a CSV with date, q1, and q2 columns in chronological row order.

    Args:
        source: Path to a UTF-8 CSV or open text stream positioned at its header.

    Returns:
        Validated history with ISO session dates and decimal market rates.

    Raises:
        ValueError: If the CSV structure or any required field is invalid.
        OSError: If the path or stream cannot be read.
    """
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            return _read_quote_history(stream)
    return _read_quote_history(source)


def _read_quote_history(source: TextIO) -> QuoteHistory:
    """Parse an open CSV stream and validate its observations.

    Args:
        source: Text stream positioned at the CSV header.

    Returns:
        Calendar dates and quotes aligned in the original row order.

    Raises:
        ValueError: If the header, rows, or resulting quote history are invalid.
    """
    reader = csv.reader(source, strict=True)
    dates: list[date] = []
    quotes: list[tuple[float, float]] = []
    required_columns = ("date", "q1", "q2")

    try:
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise ValueError("duplicate CSV column name")
        if not set(required_columns).issubset(header):
            raise ValueError("CSV must contain date, q1, and q2 columns")
        indices = tuple(header.index(column) for column in required_columns)

        for row in reader:
            line = reader.line_num
            if len(row) != len(header):
                raise ValueError(f"wrong number of fields at CSV line {line}")
            raw_date, raw_q1, raw_q2 = (row[index].strip() for index in indices)
            if not raw_date or not raw_q1 or not raw_q2:
                raise ValueError(f"missing value at CSV line {line}")

            try:
                session_date = date.fromisoformat(raw_date)
            except ValueError as error:
                raise ValueError(f"invalid date at CSV line {line}") from error
            if session_date.isoformat() != raw_date:
                raise ValueError(f"expected YYYY-MM-DD at CSV line {line}")

            try:
                quote = (float(raw_q1), float(raw_q2))
            except ValueError as error:
                raise ValueError(f"invalid rate at CSV line {line}") from error

            dates.append(session_date)
            quotes.append(quote)
    except csv.Error as error:
        raise ValueError(f"malformed CSV at line {reader.line_num}") from error

    return QuoteHistory(
        dates=np.asarray(dates, dtype="datetime64[D]"),
        quotes=np.asarray(quotes, dtype=np.float64).reshape(-1, 2),
    )

