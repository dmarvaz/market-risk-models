# End-of-Day Risk Architecture

The module models a controlled EOD chain and a single corrected-data rerun:

```text
Market data -> Validation -> Pricing -> Risk -> Reconciliation -> Report
                    |                                      ^
                    +---- correction and governed rerun ---+
```

Risk is an empirical 99% quantile of position P&L:

$$
VaR_{0.99}=\widehat F^{-1}_{-\Delta P}(0.99).
$$

Upstream load, pricing, and downstream reporting are deliberately small mock functions so stage behavior is observable and testable.

## Assumptions and limitations

This is synchronous, in-memory orchestration. Production EOD requires immutable run identifiers, lineage, entitlements, calendars, snapshots, idempotency, distributed scheduling, alerting, approvals, recovery objectives, and durable audit logs. Robust-z validation is illustrative.

## Run

```bash
pytest models/eod_architecture/tests -q
```

## References

BCBS 239, *Principles for effective risk data aggregation and risk reporting*; Basel Committee, FRTB standards.
