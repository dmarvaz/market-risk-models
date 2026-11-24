# Taylor VaR

For risk-factor change $X$, a portfolio P&L expansion around today is

$$
\Delta V\approx\nabla V^T X+\frac12X^THX.
$$

Delta-normal VaR retains only the gradient:

$$
\operatorname{VaR}_\alpha=z_\alpha\sqrt{\nabla V^T\Sigma\nabla V}.
$$

Delta-gamma VaR simulates the quadratic approximation. `full_revaluation_var` accepts a vectorized pricer, enabling a like-for-like benchmark for options and other non-linear instruments.

## Assumptions and limitations

Risk-factor changes are Gaussian and covariance is stable. Delta-normal ignores curvature. Delta-gamma ignores third and higher orders and may behave poorly for discontinuities, large shocks, changing implied volatility, or near-expiry options. Full revaluation is only as sound as its scenario model and pricer.

## Run

```bash
pytest models/taylor_var/tests -q
```

## References

Glasserman, Heidelberger and Shahabuddin, “Portfolio Value-at-Risk with Heavy-Tailed Risk Factors”; McNeil, Frey and Embrechts; Danielsson.
