# Monte Carlo Value at Risk

Monte Carlo VaR draws correlated risk-factor returns, maps each scenario to portfolio loss, and estimates

$$
\widehat{\operatorname{VaR}}_\alpha=\widehat F_L^{-1}(\alpha).
$$

The engine supports Gaussian dependence and a multivariate Student-t construction with covariance-preserving scale. Unlike closed-form parametric VaR, simulation can accommodate non-Gaussian elliptical tails and can feed non-linear revaluation functions in larger systems.

## Assumptions and limitations

- Input means, covariance, and optional degrees of freedom describe the horizon.
- Scenarios are independent and the supplied mapping is correct.
- Quantile sampling error can be material at high confidence. Elliptical models still impose symmetric dependence, and this linear portfolio implementation does not itself reprice instruments.

## Run

```bash
pytest models/var_monte_carlo/tests -q
```

The notebook displays the simulated loss histogram and VaR cutoff.

## References

Glasserman, *Monte Carlo Methods in Financial Engineering*; McNeil, Frey and Embrechts, *Quantitative Risk Management*; Danielsson, *Financial Risk Forecasting*.
