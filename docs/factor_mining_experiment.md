# Factor mining experiment record

Status: **RESEARCH-VALIDATED FACTOR / DEPLOYMENT REJECTED**

Follow-up status: **SIZE/INDUSTRY-INDEPENDENT EVIDENCE PASSED / CONSTRAINED DEPLOYMENT
REJECTED**. The complete post-hoc attribution record is in
[`turnover_neutralization_experiment.md`](turnover_neutralization_experiment.md).

The project found one repeatable factor, `low_turnover_20`, without hiding the failed
paths that preceded it. Raw market data, licensed data, and generated reports remain
local and ignored by Git. Committed code contains the formulas, frozen gates, tests,
and reproduction scripts.

## Validated factor

For security *i* on formation date *t*:

```text
turnover(i, d) = TDX daily volume(i, d) / point-in-time free-float shares(i, d)
low_turnover_20(i, t) = -log(mean(turnover(i, t-19:t)))
```

Free-float shares come from local TongdaXin `gbbq` category 5/9 effective events and
are aligned backward as-of event date. TDX stores the post-event field in units of
ten-thousand shares. Prices used for returns are Tencent qfq; TDX unadjusted prices are
used only for structural-data audits. The signal is formed monthly and predicts the
next-open to 21st-next-open excess return.

That return description applies to the original mining and replication runs. A later
audit found negative qfq opens for two live securities. The formal neutralization
robustness run therefore uses Tencent hfq opens on a shared market calendar, preserves
the qfq run as an invalid diagnostic, and documents suspension execution rules. It does
not rewrite the historical search trail.

The economic implementation holds the top 100 of a 500-stock universe equally. An
existing holding is retained while its factor percentile is at least 0.60. Performance
is measured relative to the contemporaneous eligible equal-weight universe and charges
20 bp per one-way traded notional.

## Replication evidence

| Sample | Period | Mean RankIC | HAC one-sided p | Positive years | Net active/month | Net IR | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Point-in-time CSI 500 discovery | 2020–2022 | 0.0820 | 0.000065 | — | — | — | BH-FDR pass |
| Point-in-time CSI 500 validation | 2023–2024 | 0.0900 | — | 5/5 over 2020–2024 | +0.433% | 0.584 | research gate pass |
| Ex-index hash bucket A | 2020–2024 | 0.1117 | 7.2e-12 | 5/5 | +0.567% | 0.629 | Bonferroni replication pass |
| Ex-index hash bucket B | 2020–May 2026 | 0.1022 | 2.0e-14 | 6/7 | +0.197% | 0.252 | deployment gate fail |

Bucket A and B are asset-disjoint under `sha256(asset) modulo 2`. Each month selects
the top 500 stocks by trailing-60-day actual TDX amount after excluding same-month CSI
300 and CSI 500 constituents. Both buckets had 100% structural-data coverage. Bucket B
failed the frozen deployment gate because early-2026 IC was negative and net IR was
below 0.30, even though full-period IC and cost-adjusted alpha remained positive.

In the follow-up common-sample test, fully neutralized RankIC was 0.1160 in bucket A and
0.1030 in bucket B. Linear size and industry-mean exposures were reduced to numerical
zero. Exposure-constrained net active return was +0.491%/month with IR 0.864 in A and
+0.076%/month with IR 0.136 in B after 20 bp one-way costs. This rules out a simple
size/industry explanation for the factor IC but does not overturn the deployment reject.

The honest conclusion is therefore narrower than “tradable alpha”: low turnover is a
strong, repeatable cross-sectional signal in these samples, but a standalone long-only
implementation is exposed to regime reversal and is not approved for deployment.

## Complete search trail

1. A frozen 41-candidate price/volume screen on CSI 300 found no candidate satisfying
   discovery FDR, validation IC, annual consistency, and cost-adjusted spread together.
2. `rev_3` failed the 2025–May 2026 CSI 300 holdout (IC -0.0175; net -0.482%/month).
3. `low_vol_60` had strong CSI 500 IC but a negative cost-adjusted long-short return.
4. CSI 500 `rev_3` failed its recent-year and net-return gates.
5. `low_skew_60` was statistically stable in ex-index bucket A but failed after cost;
   its buffered long-only implementation then failed on bucket B.
6. Eight structural candidates were screened with BH-FDR. The frozen winner,
   `low_float_share_growth_120`, failed its 2025–May 2026 holdout.
7. The two prequalified turnover horizons entered an asset-disjoint replication.
   `low_turnover_20` won on bucket A and retained strong IC and positive net alpha on B,
   while missing the stricter deployment gate.
8. A single disclosed adaptive 50/50 turnover–reversal composite failed on CSI 300;
   no further weights or horizons were tried.

## Data and implementation audits

- Tencent qfq pagination was changed from yearly requests to backward 640-row pages.
  A 1,666-row real-stock comparison matched every OHLC value; volume differed only by
  CSV floating precision. The new path also repaired a previously truncated cache.
- TDX `gbbq` decoding produced 116,358 valid category 5/9 events across 5,601 assets.
- Local TDX turnover was cross-checked against 19,727 Eastmoney observations from 16
  securities: correlation 0.99993 and median ratio 0.99983.
- Factor future-mutation tests verify that changing later prices or structure fields
  cannot alter an earlier factor value.
- Nonpositive OHLC rows are marked ineligible and never used to construct returns.
- Point-in-time membership is used throughout; current constituents are not backfilled.
- The two ex-index panels lack a separate point-in-time ST-status feed and conservatively
  record this limitation; replication should be repeated with historical status flags.

## Verification status

- Full offline suite after the neutralization extension: **27 tests passed**.
- A-bucket selection and B-bucket confirmation were rerun into separate directories.
- All seven compared candidate summaries, monthly outputs, yearly outputs, and JSON
  decision files had identical SHA-256 hashes across the two runs.
- Windows verification uses `osqp>=1.0,<1.1`; `osqp 1.1.3` caused an access violation
  during pytest collection in the local Python 3.10 environment and is excluded.

## Interpretation and validity threats

This is an observational return-prediction relationship, not a causal estimate. The
economic interpretation is consistent with an illiquidity/neglected-stock premium, but
the experiment cannot distinguish compensation for risk from mispricing.

The main validity threats were checked explicitly:

- **Look-elsewhere and forking paths:** the first library used BH-FDR; turnover
  replication admitted only two prequalified horizons and used a Bonferroni threshold.
  Adaptive stages and every negative result are disclosed.
- **Survivorship:** monthly historical index membership and historical ex-index selection
  are used; delisted names remain in historical unions when data exist.
- **Selection/Berkson effects:** CSI 500 and top-liquidity ex-index filters condition the
  sample. Results should not be generalized to all A-shares without further testing.
- **Simpson/regime effects:** annual IC is reported. The early-2026 sign reversal is the
  reason deployment remains rejected despite strong pooled results.
- **Regression to the mean:** asset-disjoint A/B replication reduces, but does not remove,
  the risk that the discovery period was unusually favorable.
- **Reverse causality:** formation data precede future returns, although common latent
  risk and attention variables can drive both turnover and returns.

## Reproduction

The local data paths below are examples; generated data and reports are intentionally
ignored by Git.

```bash
python scripts/build_structural_panel.py \
  --data data/real/liquid_bucket_a_tdx_2020_2026.parquet \
  --tdx-root "D:/path/to/tongdaxin/vipdoc" \
  --gbbq "D:/path/to/tongdaxin/T0002/hq_cache/gbbq" \
  --output data/real/liquid_bucket_a_structural_2020_2026.parquet

python scripts/replicate_turnover_bucket_a.py \
  --data data/real/liquid_bucket_a_structural_2020_2026.parquet

python scripts/confirm_turnover_bucket_b.py \
  --data data/real/liquid_bucket_b_structural_2020_2026.parquet \
  --selection reports/turnover_bucket_a_replication/selection.json
```

Every result file records the input SHA-256, frozen gate, and complete monthly/annual
output. This record is suitable for a resume project only with the deployment rejection
and 2026 limitation retained.
