# Reconciliations

Reconciliation aligns instruments from two sources and evaluates the absolute break

$$
d_i=A_i-B_i,\qquad \text{matched}_i=\mathbf 1\{|d_i|\leq\tau_i\}.
$$

Tolerance $\tau_i$ can be instrument-specific with a controlled default. Outer joining ensures missing instruments are visible rather than silently discarded. The report retains both values, difference, tolerance, and status.

## Assumptions and limitations

Instrument identifiers and valuation units must already be normalized. Absolute tolerances are simple and transparent, but real systems often combine currency, relative, materiality, quantity, lifecycle, and product-specific rules. Aggregated matches can hide offsetting trade-level breaks; timing and version mismatches need separate controls.

## Run

```bash
pytest models/reconciliations/tests -q
```

## References

BCBS 239; Basel Committee, *Principles for operational resilience*; standard product-control and market-risk reconciliation practice.
