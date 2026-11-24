# Market Data Validation

The validator flags missing observations, stale runs, excessive daily jumps, and robust outliers. For return $r_t$, median $m$, and median absolute deviation $MAD$,

$$
z_t^{MAD}=0.6745\frac{|r_t-m|}{MAD(r)}.
$$

The result is a long-form break report with date, instrument, check, and observed value. This shape is convenient for workflow queues and trend reporting.

## Assumptions and limitations

- Inputs are chronological prices in consistent units and calendars.
- Repeated prices can be legitimate for illiquid instruments; large jumps can be correct market moves.
- Column-wise univariate checks do not validate curves, surfaces, cross-rates, arbitrage constraints, corporate actions, or source consensus. Thresholds require asset-specific governance.

## Run

```bash
pytest models/market_data_validation/tests -q
```

## References

BCBS 239; Basel Committee, *Minimum capital requirements for market risk*; Hampel et al., *Robust Statistics*.
