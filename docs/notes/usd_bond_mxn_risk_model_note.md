# Model Note: USD/MXN Risk Engine Evolution

## Executive Summary

The engine measures market risk in MXN for a 2Y USD bond with USD 1,000,000 face value and a 5% coupon. U.S. yields drive the bond's USD value, and USD/MXN spot determines its translation into MXN. MXN appreciation lowers the translated value, all else equal. Over five releases, the engine progressed from bond valuation and rates risk to joint rates, FX, and volatility stress, with a short USD forward and a long European USD put as hedge alternatives.

## Model Evolution (v0.1.0 to v0.5.0)

The **Fixed Income Core (v0.1.0)** bootstraps annual discount factors $D_1=(1+q_1)^{-1}$ and $D_2=(1-q_2 D_1)/(1+q_2)$ from the 1Y rate $q_1$ and 2Y par quote $q_2$. The USD bond PV is the sum of discounted cash flows. Full revaluation rebuilds the curve after each quote shock. Taylor estimates use local quote sensitivities and include curvature at second order. The 1Y hedge offsets parallel DV01. Component ES applies the portfolio's tail scenario weights to each leg, including a fractional weight at the tail boundary.

In **v0.2.0**, each out-of-sample 99% Historical VaR forecast uses the empirical loss quantile from a rolling window of 250 prior daily rate shocks. The backtest records an exception when the next day's loss on the fixed bond position under Hypothetical P&L (HPL) exceeds that forecast. Kupiec tests unconditional coverage, and Christoffersen tests serial independence of the daily exception indicator.

The **Cross-Asset Risk Engine (v0.3.0)** aligns absolute changes in $q_1$ and $q_2$ with log returns $r_{\mathrm{fx}}=\Delta\ln S$, where $S$ is MXN per USD. PCA diagonalizes the factor correlation matrix. With MXN P&L sensitivities $w$ and factor covariance $\Sigma$, Euler attribution allocates variance $w^\top\Sigma w$ through contributions $w_i(\Sigma w)_i$.

The **FX Valuation Layer (v0.4.0)** prices a forward in MXN as $N(SD_{\mathrm{USD}}-KD_{\mathrm{MXN}})$ for signed USD notional $N$ and strike $K$. FX discount factors use continuous compounding, with the 1Y U.S. quote as the USD rate. The inception strike is the at-the-money forward rate $F=SD_{\mathrm{USD}}/D_{\mathrm{MXN}}$. Stress revalues both legs at shocked yields and spot, keeping the contract terms fixed. Full revaluation less first-order Taylor captures curvature and rates–FX interaction.

In **v0.5.0**, Garman–Kohlhagen prices the European put as `N[KDMXNΦ(−d2)−SDUSDΦ(−d1)]` for positive USD notional `N`, with `d1=ln⁡(F/K)/(σ√T)+σ√T/2` and `d2=d1−σ√T`. Here `Φ` is the standard normal CDF, `σ` is annualized volatility, and `T` is time to expiry in years. The put matches the forward's absolute notional, tenor, and strike. The FX layer includes an implied volatility solver (Newton-Raphson with raw vega and a bisection fallback within no-arbitrage bounds). The option stress measures shocked value less initial premium. Its Taylor approximation uses spot delta and gamma, vega, and USD rho. The nonlinear residual captures omitted effects including Vanna, Volga, and higher-order terms under joint spot and volatility shocks.

## Quantitative Findings

| Release or control | Verified result |
| --- | --- |
| Engineering baseline | 94/94 offline pytest tests passing, `ruff` clean, and 15/15 green CI runs. |
| v0.1.0 — Rates risk | The parallel-DV01-neutral book retains steepener exposure. Full revaluation and Taylor diverge under stress. Fractionally weighted Component ES reconciles to portfolio ES. |
| v0.2.0 — OOS backtest | FRED DGS1 and DGS2, 2022–2024. Evaluation window 2023-01-05 to 2024-12-31. Exceptions 4/498 overall and 2/250 in the last 250 sessions (Basel Green zone). Kupiec coverage $p=0.647660$. Christoffersen independence $p=0.798898$. |
| v0.3.0 — Factor risk | Aligned FRED 1Y/2Y and Banxico USD/MXN FIX (SF43718), 2022–2024. PCA explained variance was PC1 63.26% (rates level), PC2 33.24% (USD/MXN FX), and PC3 3.50% (rates slope). Daily P&L volatility was approximately 155,378.45 MXN. Euler variance shares were 96.99% FX and 3.01% US rates. |
| v0.4.0 — Base market and forward | Common close 2024-12-31. US 1Y 4.16%, US 2Y 4.25%, and FIX 20.7862. Bond PV 1,014,101.16 USD. The 1Y short forward has a notional of -1,014,101.16 USD and an ATMF strike of 22.036261. |
| v0.5.0 — Put and expiry | The 1Y long put has a strike of 22.036261, base volatility of 12%, and an initial premium of 967,432.18 MXN. The expiry chart shows a bond-plus-put P&L floor of +300,255.71 MXN with the bond's USD PV held fixed and the initial cash premium deducted. |

Both scenarios apply +100 bp to US 1Y and 2Y yields. The put revaluation also applies +5 volatility points. All P&L amounts are in MXN.

| P&L measure | Risk-Off (+15% spot) | Adverse (-15% spot) |
| --- | ---: | ---: |
| Bond alone | +2,714,047.68 | -3,492,915.08 |
| Forward leg | -2,801,684.13 | +3,204,076.81 |
| **Bond + Forward** | **-87,636.45** | **-288,838.27** |
| Bond + Forward loss reduction | — | 91.7% |
| Bond + Forward Taylor | — | -321,635.22 |
| Bond + Forward nonlinear residual | — | +32,796.95 |
| **Bond + Put** | **+2,215,772.74** | **-1,001,462.35** |
| Bond + Put loss reduction | — | 71.3% |
| Put leg full revaluation | -498,274.94 | +2,491,452.73 |
| Put leg Taylor | -190,194.60 | +2,697,750.50 |
| Put leg nonlinear residual | -308,080.34 | -206,297.77 |

## Limitations & Governance

The USD discount curve has two nodes.
The bond uses discrete annual discounting, while the FX forward and option layers use continuous compounding without an OIS curve or collateral convention.
The FX layer fixes the MXN rate at 10%, and the option model uses flat volatility across strikes.

Snapshots in `data/reference/` fix the input data for reproducible runs. Snapshots currently lack integrity manifests (e.g., SHA-256 hashes) for pre-run verification. The decoupled Banxico fetcher supports fallback, while live retrieval depends on the external provider and `BANXICO_TOKEN`. The pipeline lacks automated pre-run checks for stale prices and anomalous jumps. A corrupt feed can produce a spurious reported loss through misvaluation.

The engine serves as an auditable methodology laboratory and carries no regulatory model approval.

## Conclusion

The forward delivers greater loss reduction in the Adverse scenario, and the put retains a gain in Risk-Off. The engine supports comparison on a common valuation basis, with full revaluation as the scenario benchmark and Taylor residuals available for model review.
