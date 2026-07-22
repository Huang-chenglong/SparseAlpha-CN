# Low-turnover size and industry neutralization record

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-22
- Verification Status: VERIFIED after deterministic re-run
- Version Label: turnover_neutralization_v1

## Decision

Status: **INDEPENDENT FACTOR EVIDENCE PASSED / CONSTRAINED DEPLOYMENT REJECTED**

The original `low_turnover_20` signal is not explained away by float market
capitalisation or Shenwan level-1 industry. The fully neutralized factor passed the
frozen attribution gate on both asset-disjoint universes. The exposure-constrained
portfolio remained positive after the same 20 bp one-way cost in both universes, but
bucket B achieved a net information ratio of only 0.136, below the frozen 0.30 economic
gate. Deployment therefore remains rejected.

This is a post-hoc robustness study. The original raw-factor result was known before
the neutralization protocol was frozen. Neutralized outcomes were not inspected before
the controls, samples, multiplicity correction, and gates in
`configs/turnover_neutralization.yaml` were written.

## Data and point-in-time alignment

The factor continues to use local TongdaXin daily volume and `gbbq` category 5/9
free-float share events. For stock *i* and day *d*:

```text
turnover(i, d) = TDX volume(i, d) / point-in-time float shares(i, d)
low_turnover_20(i, t) = -log(mean(turnover(i, t-19:t)))
float_market_cap(i, t) = TDX unadjusted close(i, t) * float shares(i, t)
```

Free-float events are aligned backward as-of their effective date. Market cap therefore
uses the unadjusted price and share count known at formation, not a present-day share
count or a forward-adjusted price.

Industry comes from the official Shenwan stock-classification change-history workbook,
`StockClassifyUse_stock.xls`. Its 12,876 rows cover 5,888 securities. `计入日期` is
normalized to the effective calendar date, and the latest record on or before formation
is selected. The first two digits of the six-digit industry code define the level-1
control. The downloaded raw workbook SHA-256 is
`ae04a5df32fb55841319585bf2519ea99745c0d4fddfd3e0b1dac339179e089f`; the normalized
Parquet SHA-256 is
`25f50629fb8baf978ec79306d5aee67e64deb604430fe096dbf040a8af4c35be`.

The industry source is a current official reconstruction of classification history, not
a sequence of archived vintage files. Effective dates prevent future event alignment,
but later corrections to the workbook remain a possible revision-bias channel.

All three score variants use the same formation sample: factor, positive point-in-time
float market cap, and historical industry must be present. The mean common-sample
coverage was 99.990% in bucket A and 99.990% in bucket B; the minimum monthly coverage
was 99.8%. Outcomes are not used to decide whether a row enters this sample.

## Return-label correction and suspension handling

The first neutralization diagnostic exposed negative Tencent qfq opens for `600096`
and `000933` in April 2020. Those values were provider adjustment artifacts rather than
delistings: both securities subsequently had more than 1,500 valid observations. The
qfq-label run was invalidated before hfq outcomes were inspected.

The formal run downloads Tencent hfq OHLC for all 4,273 assets and uses a shared A-share
trading calendar:

```text
future_return_20(i, t) = hfq_open(i, market_day(t)+21)
                         / hfq_open(i, market_day(t)+1) - 1
```

Entry and exit may wait at most five market sessions for a positive open. If entry is
still unavailable, the intended sleeve remains cash with zero return. If an entered
position cannot exit, it is marked at the last hfq close in the execution window. The
portfolio still pays cost on intended target turnover, making the cost treatment
conservative for unfilled entries. No observation or whole month is deleted.

The hfq cache contains 4,273/4,273 requested assets and has combined SHA-256
`c748a1011af889320fa64c1d0b8a62ff8db7cf55ad5aaa994e16b1acbae44a68`.
Bucket A used 29,980 ordinary open-to-open returns, five cash cases, and 11 stale-close
marks. Bucket B used 38,472 ordinary returns, seven cash cases, and 16 stale-close marks.
Both panels achieved 100% final return coverage. Median absolute qfq-versus-hfq return
differences were 0.413% and 0.356%, confirming that the return-source correction was
material enough to report.

## Cross-sectional neutralization

Within each formation month, the raw factor is 3-MAD winsorized. Define:

```text
s(i,t)  = z(log(float_market_cap(i,t)))
s2(i,t) = s(i,t)^2 - mean_j(s(j,t)^2)
```

The size-neutral score is the standardized residual from:

```text
winsorized_low_turnover = intercept + beta1*s + beta2*s2 + residual
```

The primary score adds contemporaneous Shenwan level-1 fixed effects:

```text
winsorized_low_turnover = intercept + beta1*s + beta2*s2
                          + sum_k gamma_k*industry_k + residual
```

Regressions are equal-weight monthly OLS because factor IC and the benchmark are also
equal-weight. No missing size or industry value is imputed. Residuals are standardized
only after regression.

The raw low-turnover score was actually **large-cap exposed**, not small-cap exposed, in
these universes. Its mean Pearson correlation with standardized log float cap was 0.620
in A and 0.574 in B; mean Spearman exposure was 0.604 and 0.560. After full
neutralization, mean absolute linear size exposure was below `2e-15`, and maximum
absolute industry mean was below `5e-14`. Residual rank-size correlations were 0.0218
and 0.0183, showing a small remaining nonlinear rank relationship rather than linear
OLS leakage. Raw and fully neutralized Top-100 lists overlapped by 56.4 and 57.6 names
on average.

## Statistical results

Monthly RankIC is Spearman correlation between the formation score and the shared-
calendar future return. Mean-IC tests use a one-sided HAC t-test with at most three
Bartlett lags. The two neutralized hypotheses in each universe receive a Bonferroni
factor of two. The primary factor must pass independently in both universes.

| Universe and score | Months | Mean RankIC | Bonferroni p | Positive IC years | Net active/month | Net IR |
|---|---:|---:|---:|---:|---:|---:|
| A raw | 60 | 0.1155 | reference | 5/5 | +0.537% | 0.635 |
| A size neutral | 60 | 0.1270 | 1.41e-14 | 5/5 | +0.614% | 0.788 |
| A size + industry neutral | 60 | 0.1160 | 1.92e-19 | 5/5 | +0.609% | 0.994 |
| B raw | 77 | 0.1050 | reference | 6/7 | +0.104% | 0.143 |
| B size neutral | 77 | 0.1161 | 6.12e-16 | 6/7 | +0.002% | 0.002 |
| B size + industry neutral | 77 | 0.1030 | 7.95e-21 | 6/7 | +0.127% | 0.215 |

The Top-100 comparison retains a stock while its score remains in the top 40%, then
fills vacancies by score. It pays 20 bp on one-way traded notional. The statistical
attribution gate passed for the fully neutralized score in both A and B. The gap between
IC and cost-adjusted return, especially for B size-only, shows why statistical and
economic tests are kept separate.

Annual fully neutralized IC remained positive from 2020 through 2025 in bucket B, but
reversed to -0.0174 in January-May 2026. The corresponding Top-100 net active return was
-3.40% per month in that five-month partial year. Neutralization therefore did not
remove the previously identified regime risk.

## Exposure-constrained implementation

For each month, the buffered Top-100 equal-weight vector is treated as a target. A
convex least-squares projection over the full common-sample universe enforces:

```text
sum(weights) = 1
0 <= stock_weight <= 2%
abs(portfolio size exposure - benchmark size exposure) <= 0.05
abs(portfolio industry weight_k - benchmark industry weight_k) <= 2%, for every k
```

CLARABEL is used first. An earlier OSQP solution reported `optimal` but exceeded the
size limit after numerical post-processing (0.05137); the hard audit rejected it rather
than widening the constraint. CLARABEL respected every constraint to numerical
precision.

| Universe | Net active/month | Net IR | Mean traded notional | Mean active holdings | Max stock weight | Economic gate |
|---|---:|---:|---:|---:|---:|---|
| A | +0.491% | 0.864 | 1.101 | 252.3 | 1.409% | PASS |
| B | +0.076% | 0.136 | 1.092 | 252.5 | 1.285% | **FAIL** |

Maximum realized absolute size exposure was 0.0500 and maximum industry active weight
was 0.0200 in both universes. Bucket B failed because net IR was below 0.30, not because
the constraints were violated or months were omitted. The joint constrained economic
gate therefore failed and deployment remains rejected.

## Reproducibility verification

The formal command was re-run into an independent output directory. All nine compared
artifacts matched byte-for-byte: both universes' monthly score results, constrained
portfolio results, exposure diagnostics, plus `summary.csv`, `yearly_results.csv`, and
`result.json`. Representative SHA-256 values are:

| Artifact | SHA-256 |
|---|---|
| `summary.csv` | `628ed30a2b8615d38e827ceaf9eb5c19878b195d1750bbe43e32a364e503eec4` |
| `yearly_results.csv` | `19daa4743f10c081279c4734ef259919f32dd22b64f399d898fa1a6641162855` |
| `result.json` | `3048b6c12143d371bfeba9173da49127f809bda17b3adf7b2e46f1e1987099f6` |

The complete offline suite passed **27/27 tests**, including future-industry mutation,
future-outcome selection mutation, exposure orthogonality, constraint enforcement,
shared-calendar return alignment, and suspension-policy tests. An individual generated
`result.json` remains labelled `ANALYZED`; this experiment record is labelled `VERIFIED`
only because the independent re-run and hash comparison were completed afterward.

## Statistical fallacy scan

Coverage: **11/11 checked**. Overall confidence: **CAUTION** for deployment, despite
strong factor-attribution evidence.

| Fallacy | Assessment |
|---|---|
| Simpson's paradox | Annual results are reported; the 2026 reversal is visible rather than pooled away. |
| Ecological fallacy | Unit of analysis and inference is the stock-month; no investor-level inference is made. |
| Berkson's paradox | CAUTION: both universes condition on top trailing liquidity and ex-index status. |
| Collider bias | CAUTION: universe eligibility may depend on variables related to turnover and returns; no causal claim is made. |
| Base-rate neglect | Not applicable; this is not a classification or diagnostic-accuracy study. |
| Regression to the mean | Asset-disjoint A/B replication reduces but cannot eliminate favorable-period selection. |
| Survivorship bias | Historical monthly membership is used, but historical ST flags are unavailable for ex-index panels. |
| Look-elsewhere effect | Original search used BH-FDR; this follow-up tests two declared neutral variants with Bonferroni correction. |
| Garden of forking paths | CAUTION: qfq and suspension amendments were data-integrity fixes after diagnostics; all are time-ordered and disclosed. |
| Correlation versus causation | The relationship is observational and is described as prediction, not a causal liquidity effect. |
| Reverse causality | Turnover precedes the return window, but common latent risk or attention can affect both. |

## Remaining limitations

- Shenwan history is a current reconstructed history rather than archived vintages.
- The ex-index panels do not have a separate point-in-time historical ST-status feed.
- The benchmark is the common-sample equal-weight universe, not an official weighted index.
- The flat 20 bp model does not simulate limit-up/down queues, nonlinear market impact,
  borrow constraints, or capacity.
- Suspension handling is explicit and complete but simplified; unfilled intended orders
  still incur conservative cost and inventory is not carried as a separate state.
- January-May 2026 is a partial year.
- This is predictive evidence, not a causal estimate of an illiquidity premium.

## Reproduction

```bash
python scripts/fetch_sw_industry_history.py \
  --output data/cache/sw_industry_history.parquet

python scripts/download_tencent_hfq.py \
  --data data/real/liquid_bucket_a_structural_2020_2026.parquet \
         data/real/liquid_bucket_b_structural_2020_2026.parquet \
  --cache data/cache/tencent_hfq \
  --start 2019-01-01 --end 2026-07-20

python scripts/evaluate_turnover_neutralization.py \
  --bucket-a-data data/real/liquid_bucket_a_structural_2020_2026.parquet \
  --bucket-b-data data/real/liquid_bucket_b_structural_2020_2026.parquet \
  --industry-history data/cache/sw_industry_history.parquet \
  --hfq-cache data/cache/tencent_hfq \
  --output reports/turnover_neutralization_hfq_robustness
```

Generated data and result tables remain git-ignored. The committed protocol, code,
tests, and this complete decision record are sufficient to audit the research path.
