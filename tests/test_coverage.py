"""Verify the fixed-income hedge and its empirical ES attribution."""

from dataclasses import dataclass

import numpy as np
import pytest

from models.expected_shortfall.model import empirical_var_es
from models.fixed_income.bond import bond_cashflows, price_bond
from models.fixed_income.curve import bootstrap_curve
from models.fixed_income.pnl import full_revaluation_pnl
from models.fixed_income.portfolio import (
    FloatArray,
    PortfolioLeg,
    full_revaluation_pnl_by_leg,
    portfolio_var_es,
    size_parallel_dv01_hedge,
)
from models.fixed_income.scenarios import generate_quote_shocks
from models.fixed_income.sensitivities import quote_sensitivities


@dataclass(frozen=True)
class CoverageCase:
    """Long two-year bond and its parallel-DV01-neutralizing one-year hedge."""

    quotes: tuple[float, float]
    base_leg: PortfolioLeg
    hedge_leg: PortfolioLeg


@pytest.fixture(scope="module")
def coverage_case() -> CoverageCase:
    """Return the reference curve and both positions in the hedge case."""
    quotes = (0.05, 0.06)
    base_leg = PortfolioLeg(cashflows=bond_cashflows(1_000_000.0, 0.05), multiplier=1.0)
    hedge_unit_cashflows = (1.05, 0.0)
    hedge_notional = size_parallel_dv01_hedge(
        np.asarray(quotes, dtype=np.float64), base_leg, hedge_unit_cashflows
    )
    hedge_leg = PortfolioLeg(cashflows=hedge_unit_cashflows, multiplier=hedge_notional)
    return CoverageCase(quotes=quotes, base_leg=base_leg, hedge_leg=hedge_leg)


@pytest.fixture(scope="module")
def quote_shocks() -> FloatArray:
    """Return the shared seeded shock matrix from the synthetic case."""
    covariance = np.array([[4e-8, 3e-8], [3e-8, 9e-8]], dtype=np.float64)
    return generate_quote_shocks(covariance, 20_000, 2026)


def test_parallel_dv01_is_hedged(coverage_case: CoverageCase) -> None:
    """Check the reference PVs, hedge sign, and parallel DV01 offset."""
    quotes = coverage_case.quotes
    base_leg = coverage_case.base_leg
    hedge_leg = coverage_case.hedge_leg
    discount_factors = bootstrap_curve(*quotes)
    base_pv = price_bond(base_leg.cashflows, discount_factors)
    hedge_unit_pv = price_bond(hedge_leg.cashflows, discount_factors)
    dv01_base = quote_sensitivities(quotes, base_leg.cashflows, 1.0).dv01_parallel
    dv01_unit = quote_sensitivities(quotes, hedge_leg.cashflows, 1.0).dv01_parallel
    hedge_notional = hedge_leg.multiplier
    dv01_hedge = hedge_notional * dv01_unit

    assert base_pv == pytest.approx(981_581.31, rel=0.0, abs=0.005)
    assert hedge_unit_pv == pytest.approx(1.0, rel=0.0, abs=1e-12)
    assert hedge_notional < 0.0
    assert dv01_base + dv01_hedge == pytest.approx(0.0, rel=0.0, abs=1e-8)


def test_component_es_reconciles_and_hedge_reduces_es(
    coverage_case: CoverageCase, quote_shocks: FloatArray
) -> None:
    """Check ES attribution and the reduction in ES on the shared scenarios."""
    quotes = np.asarray(coverage_case.quotes, dtype=np.float64)
    legs = (coverage_case.base_leg, coverage_case.hedge_leg)
    pnl_by_leg = full_revaluation_pnl_by_leg(quotes, legs, quote_shocks)
    confidence = 0.99
    risk = portfolio_var_es(pnl_by_leg, confidence)
    _, es_base = empirical_var_es(-pnl_by_leg[:, 0], confidence)
    _, es_total = empirical_var_es(-pnl_by_leg.sum(axis=1), confidence)

    assert risk.es == pytest.approx(es_total, rel=0.0, abs=1e-9)
    assert risk.component_es.sum() == pytest.approx(es_total, rel=0.0, abs=1e-9)
    assert es_total < es_base


def test_component_es_uses_fractional_cutoff() -> None:
    """Check fractional weights and signed contributions in scenario order."""
    losses_by_leg = np.array([[5, 4], [20, -6], [6, -6], [15, -4]], dtype=np.float64)
    toy_risk = portfolio_var_es(-losses_by_leg, 0.625)

    assert toy_risk.var == 11.0
    assert toy_risk.tail_weights == pytest.approx(
        [0.0, 2.0 / 3.0, 0.0, 1.0 / 3.0], rel=0.0, abs=1e-12
    )
    assert toy_risk.component_es == pytest.approx(
        [55.0 / 3.0, -16.0 / 3.0], rel=0.0, abs=1e-12
    )
    assert toy_risk.es == pytest.approx(13.0, rel=0.0, abs=1e-12)


def test_steepener_worsens_hedged_pnl(coverage_case: CoverageCase) -> None:
    """Check that both positions lose under a minus 25/plus 25 bp steepener."""
    stress = np.array([[-0.0025, 0.0025]], dtype=np.float64)
    quotes = coverage_case.quotes
    base_leg = coverage_case.base_leg
    legs = (base_leg, coverage_case.hedge_leg)
    stress_base_pnl = float(full_revaluation_pnl(quotes, base_leg.cashflows, stress)[0])
    stress_pnl_by_leg = full_revaluation_pnl_by_leg(
        np.asarray(quotes, dtype=np.float64), legs, stress
    )
    stress_hedge_pnl = float(stress_pnl_by_leg[0, 1])
    stress_total_pnl = float(stress_pnl_by_leg[0].sum())

    assert stress_base_pnl < 0.0
    assert stress_hedge_pnl < 0.0
    assert stress_total_pnl < stress_base_pnl


def test_size_parallel_dv01_hedge_rejects_zero_unit_dv01(
    coverage_case: CoverageCase,
) -> None:
    """Reject zero hedge DV01 before the hedge ratio is calculated."""
    quotes = np.asarray(coverage_case.quotes, dtype=np.float64)
    with pytest.raises(ValueError, match="unit hedge parallel DV01 is zero"):
        size_parallel_dv01_hedge(quotes, coverage_case.base_leg, (0.0, 0.0))
