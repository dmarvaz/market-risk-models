# Parametric Value at Risk

The variance-covariance method assumes multivariate normal returns. With weights $w$, mean vector $\mu$, covariance $\Sigma$, and normal quantile $z_\alpha$,

$$
\sigma_p=\sqrt{w^T\Sigma w},\qquad
\operatorname{VaR}_\alpha=V\left(z_\alpha\sigma_p-w^T\mu\right).
$$

The diversified result retains covariance; undiversified VaR is the sum of absolute stand-alone charges.

## Assumptions and limitations

- Returns are jointly normal, covariance is positive semidefinite, and exposures are locally linear.
- Mean and covariance are stable over the horizon.
- Skewness, heavy tails, volatility clustering, options, and estimation error are not captured. Undiversified VaR is a comparison measure rather than an economic portfolio quantile.

## Run

```bash
pytest models/var_parametric/tests -q
```

The notebook compares the diversified charge with the sum of individual charges.

## References

Jorion, *Value at Risk*; Danielsson, *Financial Risk Forecasting*; Basel Committee, *Minimum capital requirements for market risk*.
