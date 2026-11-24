# VaR Backtesting

An exception occurs when realized loss exceeds forecast VaR. Kupiec tests unconditional coverage, comparing the expected exception probability $p=1-\alpha$ with the observed rate $\hat p=x/n$:

$$
LR_{uc}=-2\log\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x}\sim\chi^2_1.
$$

Christoffersen compares an independent Bernoulli exception process with a first-order Markov process:

$$
LR_{ind}=-2\log\frac{L(\hat p)}{L(\hat\pi_{01},\hat\pi_{11})}\sim\chi^2_1.
$$

The module also assigns the Basel 250-day, 99% green (0–4), yellow (5–9), or red (10+) traffic light.

## Assumptions and limitations

Forecasts and losses must be aligned, clean, and expressed at the same horizon. Small samples give low test power; coverage can pass while loss magnitude is poor. The traffic light is specific to its regulatory convention.

## Run

```bash
pytest models/backtesting/tests -q
```

## References

Kupiec (1995); Christoffersen (1998); Basel Committee, *Supervisory framework for the use of backtesting*.
