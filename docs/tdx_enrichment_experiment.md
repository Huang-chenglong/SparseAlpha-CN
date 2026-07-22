# TongdaXin turnover enrichment audit

Status: **VERIFIED DATA IMPROVEMENT / MODEL STILL REJECTED**

This experiment replaces inferred Tencent turnover fields with local TongdaXin actual volume
and traded amount on exact date/security matches. Tencent qfq OHLC, historical CSI 300
membership, and backward-as-of Wind ESG remain unchanged. Raw TongdaXin files and the enriched
Parquet panel are local-only and excluded from Git.

## Coverage

| Item | Result |
|---|---:|
| Historical CSI 300 union | 469 securities |
| TongdaXin securities found | 459 |
| Raw panel rows | 668,228 |
| Exact TongdaXin row matches | 655,632 |
| Overall row coverage | 98.12% |
| Train month-end coverage | 97.85% |
| Validation month-end coverage | 99.33% |
| Test month-end coverage | 99.35% |

The ten unavailable files belong primarily to securities that later delisted or merged. Their
qfq prices remain available from the existing Tencent cache. Their estimated turnover is source
labelled, excluded from Amihud calculation, and median-filled in the existing monthly
cross-sectional preprocessing.

The local download also exposed a provider-unit issue: Tencent-derived volume was 100 times the
TongdaXin actual volume for 23 STAR Market securities. This constant scale cancels almost exactly
inside the stock-level volume-surprise ratio, but it materially biases the amount-based Amihud
feature. The enriched panel uses TongdaXin actual volume and amount for these rows.

## Signal comparison

| Metric | Tencent inferred turnover | TongdaXin actual turnover |
|---|---:|---:|
| Validation mean RankIC | -0.05735 | -0.05906 |
| Locked-test mean RankIC | -0.00275 | -0.00468 |
| Train Amihud mean RankIC | +0.01492 | -0.00654 |
| Validation Amihud mean RankIC | +0.03336 | +0.03296 |
| Test Amihud mean RankIC | +0.00896 | +0.01194 |
| Final Ridge Amihud coefficient | +0.00368 | +0.00027 |

The corrected data changes the learned training relationship and reduces the final model's use of
Amihud. The preconfigured validation gate remains `0.01`, so the deployment decision remains
`REJECT`. The locked test interval is retained as a diagnostic and is not used to reverse this
decision.

## Portfolio comparison

| Strategy | Original annual return | TongdaXin annual return | TongdaXin max drawdown |
|---|---:|---:|---:|
| Eligible equal weight | -3.36% | -3.36% | -19.92% |
| Top-20 equal weight | -17.33% | -17.81% | -34.00% |
| Mean variance | -12.25% | -12.34% | -25.73% |
| MV + L1 turnover | -12.35% | -12.50% | -25.92% |
| SCAD + L1 turnover | -11.01% | -13.16% | -26.18% |
| SCAD + ESG | -11.45% | -14.02% | -28.16% |

The improved turnover data does not create alpha. It makes the negative result more credible by
removing an avoidable amount approximation and a STAR Market volume-unit inconsistency.

## Numerical and reproducibility checks

- All qfq OHLC values and date/security keys are byte-for-byte identical before and after enrichment.
- All 96 convex optimizer calls returned `optimal`; 24 Top-K calls used the deterministic closed form.
- Maximum recorded constraint residual: `2.22e-16`.
- Minimum SCAD+ESG portfolio-minus-benchmark ESG gap: `-8.68e-9`, within solver tolerance.
- Two consecutive runs produced identical SHA-256 hashes for the summary, monthly returns,
  predictions, optimizer diagnostics, and model metadata files.
- Offline suite: 11 tests passed, including two TongdaXin parser/enrichment regression tests.

## Reproduction

```bash
python scripts/enrich_tdx_data.py \
  --tdx-root "D:/path/to/tongdaxin/vipdoc"
python -m sparsealpha.pipeline --config configs/real.tdx.example.yaml
```

The adapter preserves adjusted prices, records source labels for every row, and never publishes
local TongdaXin or licensed Wind data.
