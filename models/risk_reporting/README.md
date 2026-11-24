# Risk-Manager Reporting

The report combines asset-class VaR/ES, top Component VaR, backtesting status, and stress P&L. Its headline quantities include

$$
VaR_{total}=\sum_c VaR_c,\qquad ES_{total}=\sum_c ES_c,
$$

where the sums are presentation totals of supplied class measures, not a claim of portfolio additivity. The plotting function uses consistent titles, restrained colors, and shared visual hierarchy across three panels.

## Design principles

- Lead with limit-relevant totals, exceptions, and the worst stress.
- Preserve drill-down tables and show units, horizon, confidence, and as-of date in production.
- Rank contributors, distinguish loss from capital, and avoid decorative precision.

## Assumptions and limitations

Inputs are already approved and aligned. This example omits limits, trends, data-quality badges, ownership, commentary, and report distribution controls.

## Run

```bash
pytest models/risk_reporting/tests -q
```

## References

BCBS 239; Few, *Information Dashboard Design*; Basel Committee, FRTB standards.
