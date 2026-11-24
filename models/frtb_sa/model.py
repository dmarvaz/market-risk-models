"""Sensitivity-Based Method, simplified DRC, and RRAO calculations."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

RISK_WEIGHTS: dict[str, dict[str, float]] = {
    "GIRR": {"delta": 0.017, "vega": 0.21, "curvature": 0.017},
    "EQUITY": {"delta": 0.35, "vega": 0.77, "curvature": 0.35},
    "FX": {"delta": 0.15, "vega": 0.41, "curvature": 0.15},
    "COMMODITY": {"delta": 0.30, "vega": 0.64, "curvature": 0.30},
    "CSR": {"delta": 0.05, "vega": 0.35, "curvature": 0.05},
}

INTRA_BUCKET_CORRELATION: dict[str, float] = {
    "GIRR": 0.50,
    "EQUITY": 0.15,
    "FX": 0.60,
    "COMMODITY": 0.40,
    "CSR": 0.35,
}

INTER_BUCKET_CORRELATION: dict[str, float] = {
    "GIRR": 0.50,
    "EQUITY": 0.15,
    "FX": 0.60,
    "COMMODITY": 0.20,
    "CSR": 0.25,
}


def _aggregate_bucket(weighted_sensitivities: np.ndarray, correlation: float) -> tuple[float, float]:
    """Aggregate weighted sensitivities inside one regulatory bucket.

    Args:
        weighted_sensitivities: Risk-weighted sensitivities.
        correlation: Constant within-bucket correlation.

    Returns:
        Bucket capital ``K_b`` and net weighted sensitivity ``S_b``.
    """
    values = np.asarray(weighted_sensitivities, dtype=float)
    variance = (1.0 - correlation) * np.square(values).sum() + correlation * values.sum() ** 2
    return float(np.sqrt(max(variance, 0.0))), float(values.sum())


def _aggregate_across_buckets(bucket_table: pd.DataFrame, correlation: float) -> float:
    """Aggregate bucket capital using the prescribed cross-bucket form.

    Args:
        bucket_table: Columns ``kb`` and ``sb``.
        correlation: Constant between-bucket correlation.

    Returns:
        Risk-class capital charge.
    """
    kb_squared = float(np.square(bucket_table["kb"]).sum())
    sb = bucket_table["sb"].to_numpy(dtype=float)
    cross = correlation * (float(sb.sum() ** 2) - float(np.square(sb).sum()))
    return float(np.sqrt(max(kb_squared + cross, 0.0)))


def calculate_sbm(
    sensitivities: pd.DataFrame,
    risk_weights: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, object]:
    """Calculate delta, vega, and curvature SBM capital.

    Args:
        sensitivities: Columns ``risk_class``, ``bucket``, ``delta``, ``vega``,
            and ``curvature``.
        risk_weights: Optional nested risk weights by class and sensitivity type.

    Returns:
        Capital by risk class and sensitivity type plus bucket details.
    """
    required = {"risk_class", "bucket", "delta", "vega", "curvature"}
    if not required.issubset(sensitivities.columns):
        raise ValueError(f"sensitivities require columns {sorted(required)}")
    weights = RISK_WEIGHTS if risk_weights is None else risk_weights
    charges: dict[str, float] = {}
    detail_rows: list[dict[str, object]] = []
    for risk_class, class_frame in sensitivities.groupby("risk_class", sort=True):
        risk_class_name = str(risk_class).upper()
        if risk_class_name not in weights:
            raise ValueError(f"unsupported risk class: {risk_class_name}")
        for sensitivity_type in ("delta", "vega", "curvature"):
            bucket_rows: list[dict[str, object]] = []
            weight = float(weights[risk_class_name][sensitivity_type])
            for bucket, frame in class_frame.groupby("bucket", sort=True):
                weighted = frame[sensitivity_type].to_numpy(dtype=float) * weight
                kb, sb = _aggregate_bucket(weighted, INTRA_BUCKET_CORRELATION[risk_class_name])
                bucket_rows.append({"bucket": bucket, "kb": kb, "sb": sb})
                detail_rows.append(
                    {
                        "risk_class": risk_class_name,
                        "sensitivity_type": sensitivity_type,
                        "bucket": bucket,
                        "kb": kb,
                        "sb": sb,
                    }
                )
            bucket_table = pd.DataFrame(bucket_rows)
            key = f"{risk_class_name}_{sensitivity_type}"
            charges[key] = _aggregate_across_buckets(
                bucket_table, INTER_BUCKET_CORRELATION[risk_class_name]
            )
    charge_series = pd.Series(charges, name="capital_charge")
    return {
        "charges": charge_series,
        "bucket_details": pd.DataFrame(detail_rows),
        "total_sbm": float(charge_series.sum()),
    }


def simplified_drc(bonds: pd.DataFrame) -> dict[str, float | pd.DataFrame]:
    """Calculate a simplified default-risk charge for bond JTD exposures.

    Args:
        bonds: Columns ``bucket``, ``long_jtd``, ``short_jtd``, and ``risk_weight``.

    Returns:
        Total and bucket-level DRC.
    """
    required = {"bucket", "long_jtd", "short_jtd", "risk_weight"}
    if not required.issubset(bonds.columns):
        raise ValueError(f"bonds require columns {sorted(required)}")
    rows: list[dict[str, float | str]] = []
    for bucket, frame in bonds.groupby("bucket", sort=True):
        weighted_long = float((frame["long_jtd"].clip(lower=0.0) * frame["risk_weight"]).sum())
        weighted_short = float((frame["short_jtd"].abs() * frame["risk_weight"]).sum())
        gross_long = float(frame["long_jtd"].clip(lower=0.0).sum())
        gross_short = float(frame["short_jtd"].abs().sum())
        hedge_ratio = gross_long / max(gross_long + gross_short, np.finfo(float).eps)
        charge = max(weighted_long - hedge_ratio * weighted_short, 0.0)
        rows.append({"bucket": str(bucket), "hedge_ratio": hedge_ratio, "charge": charge})
    details = pd.DataFrame(rows)
    return {"total_drc": float(details["charge"].sum()), "bucket_details": details}


def calculate_frtb_sa(
    sensitivities: pd.DataFrame,
    bonds: pd.DataFrame | None = None,
    rrao_positions: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Calculate total educational FRTB SA capital.

    Args:
        sensitivities: SBM sensitivity records.
        bonds: Optional simplified DRC bond records.
        rrao_positions: Optional columns ``notional`` and ``weight``.

    Returns:
        SBM, DRC, RRAO, risk-class breakdown, and total charge.
    """
    sbm = calculate_sbm(sensitivities)
    drc = 0.0 if bonds is None else float(simplified_drc(bonds)["total_drc"])
    if rrao_positions is None:
        rrao = 0.0
    else:
        if not {"notional", "weight"}.issubset(rrao_positions.columns):
            raise ValueError("RRAO positions require notional and weight")
        rrao = float((rrao_positions["notional"].abs() * rrao_positions["weight"]).sum())
    charges = sbm["charges"]
    if not isinstance(charges, pd.Series):
        raise TypeError("invalid SBM charge output")
    class_breakdown = charges.groupby(charges.index.str.split("_").str[0]).sum()
    return {
        "sbm": sbm,
        "drc": drc,
        "rrao": rrao,
        "risk_class_breakdown": class_breakdown,
        "total_capital": float(sbm["total_sbm"]) + drc + rrao,
    }
