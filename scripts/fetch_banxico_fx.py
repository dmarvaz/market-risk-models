"""Download the 2022–2024 Banxico FIX (MXN per USD) reference series."""

import csv
import json
import os
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from urllib.request import Request, urlopen

_SERIES_ID = "SF43718"
_START_DATE = "2022-01-01"
_END_DATE = "2024-12-31"
_SERIES_URL = (
    f"https://www.banxico.org.mx/SieAPIRest/service/v1/series/{_SERIES_ID}"
    f"/datos/{_START_DATE}/{_END_DATE}"
)


def _parse_rates(observations: list[object]) -> dict[str, Decimal]:
    """Parse published FIX observations within the requested date range.

    Args:
        observations: Raw SIE records with fecha and dato fields.

    Returns:
        Positive FIX rates keyed by ISO observation date.

    Raises:
        ValueError: If an observation is invalid or a date is duplicated.
    """
    rates: dict[str, Decimal] = {}
    for observation in observations:
        match observation:
            case {"fecha": str(raw_date), "dato": str(raw_rate)}:
                value = raw_rate.strip()
            case _:
                raise ValueError(f"unexpected {_SERIES_ID} observation")

        if value == "N/E":
            continue
        day = datetime.strptime(raw_date, "%d/%m/%Y").date().isoformat()
        if not _START_DATE <= day <= _END_DATE:
            continue
        try:
            rate = Decimal(value)
        except InvalidOperation as error:
            raise ValueError(f"invalid {_SERIES_ID} rate on {day}") from error
        if not rate.is_finite() or rate <= 0:
            raise ValueError(f"invalid {_SERIES_ID} rate on {day}")
        if day in rates:
            raise ValueError(f"duplicate {_SERIES_ID} date {day}")
        rates[day] = rate
    return rates


def _download_rates() -> dict[str, Decimal]:
    """Fetch the FIX series using the token in the environment.

    Returns:
        Valid FIX observations keyed by ISO date.

    Raises:
        ValueError: If BANXICO_TOKEN is missing or the response is invalid.
        OSError: If the SIE request fails.
    """
    token = os.environ.get("BANXICO_TOKEN", "").strip()
    if not token:
        raise ValueError("BANXICO_TOKEN must be set")

    request = Request(_SERIES_URL, headers={"Accept": "application/json"})
    request.add_unredirected_header("Bmx-Token", token)
    with urlopen(request, timeout=30) as response:
        payload: object = json.load(response)

    match payload:
        case {"bmx": {"series": [{"datos": list(observations)}]}}:
            return _parse_rates(cast(list[object], observations))
        case _:
            raise ValueError(f"unexpected SIE response for {_SERIES_ID}")


def _write_rates(destination: Path, rates: dict[str, Decimal]) -> int:
    """Atomically replace the reference CSV with chronological FIX observations.

    Args:
        destination: Path to the reference CSV.
        rates: FIX rates keyed by ISO date.

    Returns:
        Number of observations written.

    Raises:
        ValueError: If there are no valid observations.
        OSError: If staging or replacing the CSV fails.
    """
    if not rates:
        raise ValueError(f"{_SERIES_ID} has no observations in the requested period")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged_csv = Path(staging_dir) / destination.name
        with staged_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("date", "fx_rate"))
            writer.writerows((day, format(rates[day], "f")) for day in sorted(rates))
        staged_csv.replace(destination)
    return len(rates)


def main() -> None:
    """Download and save the Banxico FIX observations."""
    project_root = Path(__file__).resolve().parents[1]
    destination = project_root / "data" / "reference" / "banxico_usdmxn.csv"
    count = _write_rates(destination, _download_rates())
    print(
        f"Wrote {count:,} FIX observations to {destination.relative_to(project_root)}"
    )


if __name__ == "__main__":
    main()
