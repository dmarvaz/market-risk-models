# Sensitivities and Option P&L

European calls and puts are priced with Black–Scholes. Daily P&L is attributed through

$$
\Delta V\approx
\Delta\,\Delta S+\frac12\Gamma(\Delta S)^2
+\nu\,\Delta\sigma+\Theta\,\Delta t+\rho\,\Delta r+\varepsilon.
$$

The implementation returns delta, gamma, vega, theta, and rho in annual and absolute-change units. It then reprices exactly and assigns the unexplained difference to residual $\varepsilon$.

## Assumptions and limitations

- European exercise, lognormal spot, constant volatility and rate, frictionless trading, and no dividends.
- Greeks are frozen at the initial state. Cross-effects, volatility smile, discrete dividends, and higher-order terms enter residual.
- Black–Scholes is a controlled teaching benchmark, not a universal production pricer.

## Run

```bash
pytest models/sensitivities_pnl/tests -q
```

## References

Black and Scholes (1973); Hull, *Options, Futures, and Other Derivatives*; Taleb, *Dynamic Hedging*.
