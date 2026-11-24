# Stressed Value at Risk

Stressed VaR applies the historical quantile to a continuous high-volatility period:

$$
\operatorname{sVaR}_\alpha=\widehat F^{-1}_{L,\,\text{stress}}(\alpha).
$$

The user may select known dates, such as 2008–2009, or let the engine choose the rolling window with maximum portfolio volatility. The result is compared with VaR from the latest window.

## Assumptions and limitations

- The selected stress period is relevant to current exposures and risk factors.
- Current weights can be mapped to historical observations without survivorship bias.
- A single past episode cannot represent every future crisis. Portfolio-specific window selection can create instability and must be independently governed.

Basel 2.5 introduced stressed VaR as an add-on. FRTB subsequently moved internal-model capital toward Expected Shortfall under stressed calibration, so this module is primarily pedagogical and useful for legacy comparison.

## Run

```bash
pytest models/stressed_var/tests -q
```

## References

Basel Committee, *Revisions to the Basel II market risk framework* and FRTB standards; Danielsson, *Financial Risk Forecasting*.
