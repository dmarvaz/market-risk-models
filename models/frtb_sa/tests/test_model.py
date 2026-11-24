"""Tests for the FRTB Standardised Approach engine."""

import numpy as np
import pandas as pd

from models.frtb_sa.model import calculate_frtb_sa, calculate_sbm, simplified_drc


def test_two_bond_bucket_aggregation() -> None:
    """Two CSR bond sensitivities follow the prescribed quadratic form."""
    sensitivities = pd.DataFrame(
        {
            "risk_class": ["CSR", "CSR"],
            "bucket": ["IG", "IG"],
            "delta": [100.0, 50.0],
            "vega": [0.0, 0.0],
            "curvature": [0.0, 0.0],
        }
    )
    result = calculate_sbm(sensitivities)
    weighted = np.array([5.0, 2.5])
    expected = np.sqrt(0.65 * np.square(weighted).sum() + 0.35 * weighted.sum() ** 2)
    assert np.isclose(result["charges"].loc["CSR_delta"], expected)


def test_total_capital_includes_sbm_drc_and_rrao() -> None:
    """Total capital reconciles its three top-level components."""
    sensitivities = pd.DataFrame(
        {"risk_class": ["GIRR"], "bucket": ["USD"], "delta": [1_000.0], "vega": [10.0], "curvature": [2.0]}
    )
    bonds = pd.DataFrame(
        {"bucket": ["IG"], "long_jtd": [100.0], "short_jtd": [0.0], "risk_weight": [0.03]}
    )
    rrao = pd.DataFrame({"notional": [200.0], "weight": [0.01]})
    result = calculate_frtb_sa(sensitivities, bonds, rrao)
    assert simplified_drc(bonds)["total_drc"] == 3.0
    assert np.isclose(result["total_capital"], result["sbm"]["total_sbm"] + 3.0 + 2.0)
