"""Download paired 2022–2024 U.S. Treasury yields from FRED."""

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

_FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_START_DATE = "2022-01-01"
_END_DATE = "2024-12-31"


def _download_series(series_id: str) -> dict[str, Decimal]:
    """Download and filter one daily Treasury constant-maturity series.

    Args:
        series_id: FRED series identifier, DGS1 or DGS2.

    Returns:
        Observed decimal rates keyed by ISO observation date.

    Raises:
        OSError: If the FRED response cannot be downloaded or read.
        ValueError: If the response has an unexpected header, a duplicate
            observation, or an invalid rate.
    """
    rates: dict[str, Decimal] = {}
    with urlopen(f"{_FRED_CSV_URL}?id={series_id}", timeout=30) as response:
        reader = csv.DictReader(line.decode("utf-8-sig") for line in response)
        columns = reader.fieldnames or []
        date_column = "observation_date" if "observation_date" in columns else "DATE"
        if date_column not in columns or series_id not in columns:
            raise ValueError(f"unexpected CSV columns for {series_id}: {columns}")

        for row in reader:
            observation_date = row.get(date_column)
            if observation_date is None or not (
                _START_DATE <= observation_date <= _END_DATE
            ):
                continue
            value = row.get(series_id)
            if value is None or value.strip() in {"", "."}:
                continue
            try:
                rate = Decimal(value) / 100
            except InvalidOperation as error:
                raise ValueError(
                    f"invalid {series_id} rate on {observation_date}"
                ) from error
            if not rate.is_finite():
                raise ValueError(f"non-finite {series_id} rate on {observation_date}")
            if observation_date in rates:
                raise ValueError(f"duplicate {series_id} date {observation_date}")
            rates[observation_date] = rate

    return rates


def _write_joined_rates(
    destination: Path,
    one_year: dict[str, Decimal],
    two_year: dict[str, Decimal],
) -> int:
    """Write date-aligned yields in the format consumed by the backtest.

    Args:
        destination: Output path for the reference CSV.
        one_year: One-year decimal yields indexed by date.
        two_year: Two-year decimal yields indexed by date.

    Returns:
        Number of dates present in both series and written to the file.

    Raises:
        ValueError: If the series have no observations in common.
        OSError: If the file cannot be written.
    """
    dates = sorted(one_year.keys() & two_year.keys())
    if not dates:
        raise ValueError("DGS1 and DGS2 have no overlapping observations")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_csv = Path(staging_dir) / destination.name
        with staged_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("date", "q1", "q2"))
            writer.writerows((day, one_year[day], two_year[day]) for day in dates)
        staged_csv.replace(destination)
    return len(dates)


def main() -> None:
    """Fetch the two Treasury series and save their overlapping observations."""
    project_root = Path(__file__).resolve().parents[1]
    destination = project_root / "data" / "reference" / "us_treasury_1y_2y.csv"
    one_year = _download_series("DGS1")
    two_year = _download_series("DGS2")
    count = _write_joined_rates(destination, one_year, two_year)
    relative_path = destination.relative_to(project_root)
    print(f"Wrote {count:,} paired observations to {relative_path}")


if __name__ == "__main__":
    main()

