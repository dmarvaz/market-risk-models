# Incremental and Component VaR

For homogeneous Gaussian VaR $V(w)=z_\alpha\sqrt{w^T\Sigma w}$, marginal and component VaR are

$$
MVaR_i=\frac{\partial V}{\partial w_i}
=z_\alpha\frac{(\Sigma w)_i}{\sqrt{w^T\Sigma w}},\qquad
CVaR_i=w_iMVaR_i.
$$

Euler’s theorem gives $\sum_i CVaR_i=V$. Incremental VaR removes one position without renormalizing the remaining weights:

$$
IVaR_i=V(w)-V(w-w_i e_i).
$$

## Assumptions and limitations

Returns are represented by a stable covariance matrix and P&L is linear. Marginal contributions are local; incremental effects are finite and need not rank positions identically. Negative hedging contributions are economically possible.

## Run

```bash
pytest models/incremental_component_var/tests -q
```

## References

Garman, “Taking VaR to Pieces”; Tasche, “Risk Contributions and Performance Measurement”; Jorion, *Value at Risk*.
