# Real-data experiment: CSI 300, 2020-2024

Status: **VERIFIED / REJECTED FOR DEPLOYMENT**

The experiment is verified because the data audit, unit tests, optimization checks, and a byte-for-byte reproducibility run passed. It is rejected for deployment because validation mean RankIC did not pass the preconfigured 0.01 gate. Negative results are retained rather than filtered after observing the test set.

## Material passport

| Item | Value |
|---|---|
| Historical universe | Monthly point-in-time CSI 300 membership from BaoStock |
| Prices | AkShare Tencent qfq OHLCV |
| ESG and industry | Licensed Wind workbook, joined backward-as-of actual rating date |
| Raw rows / securities | 668,228 / 469 |
| Membership interval | 60 months, January 2020 through December 2024 |
| Complete monthly cross-section | 295 to 300 securities |
| Train / validation / locked test | 2020-2021 / 2022 / 2023-2024 |
| Label | Next-open to 20-business-day open excess return |
| Trading cost | 20 bps one way |
| Seed | 20260720 |

Licensed ESG rows, downloaded prices, membership snapshots, and per-security predictions are excluded from Git. Only acquisition code, schemas, configuration, tests, and aggregate results are published.

## Data and leakage audit

- Every monthly membership snapshot contains exactly 300 distinct securities.
- No row has an ESG rating date later than its trading date.
- The complete factor panel contains 7,156 train rows, 3,596 validation rows, and 7,194 locked-test rows.
- The 469-security historical union is materially larger than a current constituent snapshot, demonstrating why a current-universe backtest would have survivorship bias.
- The real configuration disables size neutralization because the selected public price endpoint does not provide a trustworthy point-in-time market-cap series.

## Locked out-of-sample result

| Strategy | Annual return | Annual volatility | Sharpe | Max drawdown | Avg turnover | Avg active positions | Avg ESG gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eligible equal weight | -3.36% | 27.52% | -0.12 | -19.92% | n/a | n/a | 0.000 |
| Top-20 equal weight | -17.33% | 25.91% | -0.67 | -33.55% | 85.34% | 20.00 | 0.028 |
| Mean variance | -12.25% | 24.26% | -0.51 | -25.97% | 86.01% | 22.29 | 0.014 |
| MV + L1 turnover | -12.35% | 24.25% | -0.51 | -26.10% | 85.59% | 22.25 | 0.010 |
| SCAD + L1 turnover | -11.01% | 24.13% | -0.46 | -25.46% | 84.06% | 20.21 | 0.011 |
| SCAD + ESG | -11.45% | 24.38% | -0.47 | -26.48% | 83.46% | 20.83 | 0.075 |

Validation mean RankIC was -0.0573 and locked-test mean RankIC was -0.0028. The active return model therefore failed. SCAD still produced the intended portfolio-structure effect: relative to ordinary mean variance, it moved average holdings from 22.29 toward the theoretical minimum of 20 implied by the 5% cap, while modestly improving return, drawdown, and turnover. That optimization improvement did not create alpha and must not be interpreted as a successful trading strategy.

## Factor stability diagnosis

Several factor directions changed across regimes. For example, 60-to-5-day momentum mean RankIC moved from -0.0225 in training and -0.0543 in validation to +0.0119 in test. Twenty-day volatility moved from +0.0165 in validation to -0.0773 in test. This instability is consistent with the failed aggregate model and motivates rolling retraining, regime conditioning, and a fresh untouched evaluation interval.

## Numerical and reproducibility checks

- All 96 convex optimization calls returned `optimal`; 24 Top-K calls used the deterministic closed form.
- Maximum recorded constraint residual: `2.22e-16`.
- Minimum SCAD+ESG portfolio-minus-benchmark ESG gap: `-5.86e-9`, within solver tolerance.
- Two consecutive runs produced identical SHA-256 hashes for `summary.csv`, `monthly_returns.csv`, `predictions.csv`, and `optimizer_diagnostics.csv`.
- Offline suite: 8 tests passed, including a future-data mutation leakage test.

## Next experiment

The locked 2023-2024 test interval must not be reused for model selection. A subsequent confirmatory experiment should pre-register rolling or expanding retraining and evaluate it on a newly acquired untouched interval. Candidate extensions include point-in-time value/quality fundamentals, an official float-cap benchmark, and a suspension/limit-aware execution model.
