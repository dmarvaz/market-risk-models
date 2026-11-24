# Non-Linear Option Risk

An option transforms an approximately normal underlying return into a skewed, curved P&L distribution. The module compares

$$
\Delta V_{\Delta}=\Delta\,\Delta S,
\qquad
\Delta V_{\Delta\Gamma}=\Delta\,\Delta S+\frac12\Gamma(\Delta S)^2,
$$

with full Black–Scholes revaluation after a lognormal spot shock. It reports VaR plus skewness, excess kurtosis, and the Jarque–Bera statistic

$$
JB=\frac{n}{6}\left(S^2+\frac{K^2}{4}\right).
$$

## Assumptions and limitations

The example is a European call with constant rate and volatility. Delta-normal can understate or overstate risk depending on position sign, moneyness, and gamma; “linear underestimation” is not universal. Smile dynamics, vega shocks, jumps, and hedging are omitted.

## Run

```bash
pytest models/non_linear_risk/tests -q
```

## References

Hull, *Options, Futures, and Other Derivatives*; McNeil, Frey and Embrechts; Jorion, *Value at Risk*.
