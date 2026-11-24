# Extreme Value Theory

Block Maxima fits the Generalized Extreme Value family to non-overlapping maxima. Peaks Over Threshold models excess $Y=L-u$ with the Generalized Pareto survival function

$$
\Pr(Y>y\mid L>u)=\left(1+\xi\frac{y}{\beta}\right)^{-1/\xi}.
$$

With exceedance rate $N_u/n$, extreme VaR follows

$$
VaR_\alpha=u+\frac{\beta}{\xi}
\left[\left(\frac{n}{N_u}(1-\alpha)\right)^{-\xi}-1\right].
$$

The code fits GEV and GPD by numerical maximum likelihood, computes POT VaR/ES, and provides the Hill estimator.

## Assumptions and limitations

Observations are approximately independent and stationary in the tail. Threshold, block size, and Hill order $k$ create bias–variance trade-offs. ES is finite only for $\xi<1$. Formal use requires stability plots and dependence diagnostics.

## Run

```bash
pytest models/extreme_value_theory/tests -q
```

## References

Embrechts, Klüppelberg and Mikosch, *Modelling Extremal Events*; McNeil, Frey and Embrechts, *Quantitative Risk Management*.
