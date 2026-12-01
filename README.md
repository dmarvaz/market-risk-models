# market-risk-models

An educational, self-contained Python 3.11 repository covering
1.market-risk measurement;
2.controls;
3.end-of-day operations;
4.reporting;
5.interpretable FRTB Standardised Approach prototype.

Every example uses deterministic synthetic data; no network or external data file is required.

## Contents

| Area | Modules |
| --- | --- |
| Core risk | Historical, parametric, Monte Carlo and Taylor VaR; Expected Shortfall; stressed VaR |
| Validation | Kupiec and Christoffersen backtesting; stress tests; market-data checks; reconciliations |
| Non-linearity | Black-Scholes Greeks, P&L explain, option VaR, EVT |
| Operations | EOD orchestration, risk-manager reporting, FRTB SA |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -W error -q
ruff check . --exclude '*.ipynb'
```

Open any `models/*/notebooks/demo.ipynb` in a notebook environment, or execute all code cells with the CI runner in `.github/workflows/test.yml`.

## Scope

The implementations favor transparent formulas and small functions over production optimization. Monetary scaling is controlled by the supplied weights or sensitivities. Regulatory parameters are educational representative values and must not replace the current Basel text, jurisdictional rules, model governance, independent validation, or licensed market data.

## References

- Basel Committee on Banking Supervision, *Minimum capital requirements for market risk*.
- Danielsson, J., *Financial Risk Forecasting*.
- McNeil, Frey and Embrechts, *Quantitative Risk Management*.


## Fixed-Income What-If Lab (v0.1.0)

This project includes a deterministic curve-to-risk engine for a synthetic 2-year fixed-rate bond and a parallel-DV01-neutralizing 1-year hedge (internal market risk calculation; not regulatory FRTB).

### Run the Management Report

```bash
python -m models.fixed_income.report
