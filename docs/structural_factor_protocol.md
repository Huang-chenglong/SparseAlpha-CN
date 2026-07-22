# Structural factor experiment protocol

This second factor-mining round was frozen after the price/turnover candidate round
failed and before any share-structure factor was evaluated. It does
not alter or retest the sealed `low_skew_60`, `low_vol_60`, or `rev_3` hypotheses.

## Point-in-time inputs

The point-in-time CSI 500 membership and Tencent qfq return panel are retained. Local
TongdaXin `.day` files supply actual traded value, volume, and unadjusted close. Local
TongdaXin `gbbq` category 5 and 9 events supply the post-event free-float share count in
units of ten-thousand shares. Events are aligned backward as-of their effective date;
future events are never backfilled. Free-float market capitalisation is unadjusted close
times free-float shares, and turnover is daily volume divided by free-float shares.

The originally frozen plan named Eastmoney historical turnover as the structure source.
Before any factor was evaluated, that provider closed 979 of 995 connections after only
16 successful files. The source was therefore amended to the more direct local TDX
fields. Candidate formulas, directions, periods, portfolio, and gates were not changed.

## Frozen candidates and direction

All candidates are oriented so that larger means higher expected next-month return:

- `small_float_cap_1`: negative log current inferred float market cap.
- `small_float_cap_20`: negative log 20-day median inferred float market cap.
- `low_turnover_20` and `low_turnover_60`: negative log rolling mean turnover.
- `low_turnover_vol_60`: negative rolling volatility of log turnover.
- `turnover_cooling_20_120`: log 120-day mean minus log 20-day mean turnover.
- `low_float_share_growth_120`: negative 120-day inferred float-share growth.
- `small_illiquid_composite`: equal-weight current cross-sectional ranks of
  `small_float_cap_20` and `low_turnover_60`.

Formation is monthly. The label is open-to-open return from the next trading day to
21 trading days later, less the eligible universe's equal-weight return. Candidate
values are MAD-winsorised and standardised within the current cross-section.

## Search and confirmation

The discovery period is 2020–2022. Discovery p-values use a one-sided HAC mean test and
Benjamini–Hochberg correction across all eight candidates. Internal validation is
2023–2024. The economic test is a top-100 equal-weight long-only portfolio; an existing
holding remains while it is in the top 40% of the factor distribution, and trades pay
20 bp one way. The benchmark is the eligible CSI 500 equal-weight universe.

Only candidates satisfying every gate in `configs/structural_factor_mining.yaml` may be
selected. If more than one passes, the tie-break is frozen. The 2025–May 2026 period is
opened once for the selected candidate only. A failed holdout is reported as a failure;
thresholds and candidate direction are not changed after inspection.

## Sequential replication amendment

The preregistered CSI 500 winner, `low_float_share_growth_120`, failed its 2025–May
2026 holdout and is sealed. The same CSI 500 holdout is not reused to cycle through the
remaining candidates. Two turnover candidates had independently passed every research
gate before the holdout was opened: `low_turnover_20` and `low_turnover_60`.

They enter a separate cross-universe replication declared in
`configs/turnover_replication.yaml`. Stable hash bucket A and bucket B are asset-disjoint,
and both exclude same-month CSI 300 and CSI 500 constituents. These universes were
previously inspected for `low_skew_60`, so they are not universe-level pristine; however,
no historical turnover/share-structure field or low-turnover outcome had been computed
for either bucket. This is treated as factor-level blinding and disclosed as a limitation.

Bucket A compares only the two prequalified turnover horizons using a Bonferroni-adjusted
one-sided HAC threshold of 0.025. If one or both pass every statistical and economic gate,
the frozen tie-break selects exactly one. Bucket B then receives the selected candidate
once. Bucket B rules cannot be changed after its result is opened.

## Adaptive turnover-reversal stress hypothesis

Bucket B confirmed a very large `low_turnover_20` IC and positive cost-adjusted alpha,
but failed the deployment gate because the first five months of 2026 were negative and
the full-period net information ratio was 0.252 rather than 0.30. Earlier `rev_3` tests
showed the opposite recent-year pattern: negative in 2025 and positive in early 2026.

This motivates exactly one adaptive composite: equal current-cross-sectional z-scores of
`low_turnover_20` and `rev_3`. The 50/50 weight, 60-of-300 portfolio, buffer, cost, and
gate are frozen in `configs/turnover_reversal_composite.yaml` before the composite result
is computed. No alternative horizon or weight is tried. Because the `rev_3` component's
CSI 300 outcome was previously seen, this is an explicitly adaptive stress test rather
than a pristine confirmatory test. The turnover component and combined portfolio outcome
remain unobserved on that panel before the one-shot run.

## Post-hoc size and industry attribution amendment

After `low_turnover_20` was research-validated, a separate robustness protocol was
frozen in `configs/turnover_neutralization.yaml`. This is not retroactively described as
part of the original preregistration. It compares the raw score with equal-weight OLS
residuals against linear and squared log point-in-time float market cap, then adds
effective-date Shenwan level-1 fixed effects. Every variant uses the same complete
formation sample and the two neutral hypotheses receive a Bonferroni correction.

The economic implementation projects the buffered Top-100 target over all eligible
assets with long-only full investment, a 2% maximum stock weight, 0.05 maximum absolute
size exposure, and 2 percentage-point maximum active weight in each industry. A data
integrity amendment replaces invalid Tencent qfq return labels with hfq open-to-open
returns on a shared market calendar. Five-session unfilled entries stay in cash;
unfilled exits use the last available hfq close. All amendments and results are recorded
in `docs/turnover_neutralization_experiment.md`.
