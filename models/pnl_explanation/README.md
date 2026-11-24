# P&L Explain

Daily variation is decomposed into first-order market effects, theta/carry, new trades, and residual:

$$
PnL_{actual}=\sum_i s_i\Delta x_i+PnL_{\theta}+PnL_{new}+PnL_{residual}.
$$

The residual is defined as the exact reconciliation amount, making unexplained P&L explicit. The returned series is directly usable in a waterfall chart.

## Assumptions and limitations

Sensitivities use the same units and valuation timestamp as factor moves. The first-order market term omits gamma, vega, cross effects, fixings, model changes, reserves, fees, and data corrections unless they are separately supplied. A zero residual can be engineered by attribution definitions and does not independently prove pricing quality.

## Run

```bash
pytest models/pnl_explanation/tests -q
```

## References

Hull, *Risk Management and Financial Institutions*; BCBS 239; standard trading-book P&L attribution practice and Basel FRTB PLA guidance.
