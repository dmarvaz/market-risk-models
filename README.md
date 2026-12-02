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


## Out-of-Sample Backtesting (v0.2.0)

The backtest uses daily 1-year and 2-year U.S. Treasury constant-maturity yields from January 1, 2022 through December 31, 2024. The downloader pairs observations by date and converts percentage yields to decimal rates. The source series are [DGS1](https://fred.stlouisfed.org/series/DGS1) and [DGS2](https://fred.stlouisfed.org/series/DGS2).

Each one-day forecast applies the previous 250 paired rate changes to the prior close's curve and revalues a fixed $1,000,000 face-value, 5% coupon bond. An exception occurs when the hypothetical loss under the observed rate move exceeds the rolling 99% historical VaR.

Run from the repository root.

```bash
python scripts/fetch_fred_rates.py
python -m models.fixed_income.backtest_report
```

| Metric | Result |
|---|---:|
| Evaluation period | 2023-01-05 to 2024-12-31 |
| Exceptions over the full period | 4 / 498 |
| Exceptions over the last 250 evaluated sessions | 2 / 250 |
| Basel traffic light | Green |
| Kupiec coverage p-value | 0.647660 |
| Christoffersen independence p-value | 0.798898 |

![Realized loss versus rolling 99% historical VaR, with exceptions marked](docs/fixed_income_backtest.png)
