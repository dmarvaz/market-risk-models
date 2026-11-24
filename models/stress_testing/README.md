# Sensitivity-Based Stress Testing

For factor spot shock $\Delta x$ and volatility shock $\Delta\sigma$, the local stressed P&L is

$$
\Delta V\approx\delta\,\Delta x+\frac12\gamma(\Delta x)^2+\nu\,\Delta\sigma.
$$

Built-in scenarios cover rates $\pm100$ bps, equity $-20\%$, FX $\pm15\%$, and commodities $\pm30\%$. A custom mapping can override all scenarios. The engine reports scenario P&L and the most adverse result.

## Assumptions and limitations

- Sensitivities and shocks share units; volatility shocks are absolute.
- Cross-gamma, basis, correlation, liquidity, default, and behavioral effects are omitted.
- Taylor approximations degrade for large shocks, so material portfolios require full repricing and scenario governance. Predefined shocks are examples, not regulatory prescriptions.

## Run

```bash
pytest models/stress_testing/tests -q
```

The notebook plots scenario losses as bars.

## References

Basel Committee, *Principles for sound stress testing practices*; BIS, FRTB standards; McNeil, Frey and Embrechts, *Quantitative Risk Management*.
