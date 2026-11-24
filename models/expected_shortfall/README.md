# Expected Shortfall

Expected Shortfall is the average loss in the tail beyond VaR:

$$
\operatorname{ES}_\alpha(L)=\mathbb E[L\mid L\geq\operatorname{VaR}_\alpha(L)].
$$

For continuous distributions this equals the average of quantiles from $\alpha$ to one. ES is coherent under standard conditions and, unlike VaR, is subadditive; it therefore rewards genuine diversification and is the principal internal-model tail measure in FRTB.

## Assumptions and limitations

- Loss observations or simulations are representative and use a consistent horizon.
- The empirical conditional mean is sensitive to very few, very large tail observations.
- Discrete samples require a convention at the VaR boundary; this implementation includes all observations equal to VaR.

## Run

```bash
pytest models/expected_shortfall/tests -q
```

The notebook compares VaR and ES across confidence levels.

## References

Acerbi and Tasche, “On the Coherence of Expected Shortfall”; McNeil, Frey and Embrechts, *Quantitative Risk Management*; Basel Committee, FRTB standards.
