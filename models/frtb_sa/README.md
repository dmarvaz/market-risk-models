# FRTB Standardised Approach

The educational engine covers the Sensitivity-Based Method for GIRR, Equity, FX, Commodity, and Credit Spread Risk (CSR), with delta, vega, and curvature. Weighted sensitivity is $WS_i=RW_i s_i$. Within bucket $b$,

$$
K_b=\sqrt{\sum_i WS_i^2+\sum_{i\ne j}\rho_{ij}WS_iWS_j},
$$

and across buckets,

$$
K=\sqrt{\sum_bK_b^2+\sum_{b\ne c}\gamma_{bc}S_bS_c}.
$$

The repository uses transparent constant correlations and representative risk weights for every supported class. It also includes a simplified jump-to-default DRC with hedge benefit and conceptual RRAO as absolute notional times prescribed weight. The notebook uses bonds, a swap, equity options, and FX options.

## Assumptions and limitations

This is not a regulatory calculator. Current Basel rules contain tenor vertices, rating/sector buckets, option maturity grids, curvature scenarios, correlation scenarios, residual buckets, index rules, securitization DRC, and jurisdictional amendments not reproduced here. Validate all parameters against the applicable consolidated framework.

## Run

```bash
pytest models/frtb_sa/tests -q
```

## References

Basel Committee, *Minimum capital requirements for market risk* (MAR20–MAR33); McNeil, Frey and Embrechts; Danielsson.
