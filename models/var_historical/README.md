# Historical Value at Risk

Historical VaR replays observed joint asset returns without imposing a distribution. For portfolio return $r_{p,t}=w^T r_t$, positive loss is $L_t=-r_{p,t}$ and

$$
\operatorname{VaR}_{\alpha}(L)=\inf\{l:\widehat F_L(l)\geq\alpha\}.
$$

`historical_var` uses the most recent configurable window (250 observations by default), reports stand-alone asset VaR, and attributes the empirical scenario closest to portfolio VaR. `rolling_historical_var` produces a time series for monitoring.

## Assumptions and limitations

- The selected history is relevant to the current portfolio and preserves observed dependence.
- Returns map linearly to P&L; weights remain fixed through the horizon.
- Sparse tails, regime changes, interpolation, and an omitted crisis can materially bias the quantile. Scenario contributions are descriptive, not Euler contributions.

## Run

From the repository root:

```bash
pytest models/var_historical/tests -q
```

See `notebooks/demo.ipynb` for rolling VaR versus realized returns.

## References

Danielsson, *Financial Risk Forecasting*; McNeil, Frey and Embrechts, *Quantitative Risk Management*; Basel Committee, *Minimum capital requirements for market risk*.
