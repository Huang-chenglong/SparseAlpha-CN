# Factor mining protocol v1

This protocol was frozen before the first run of the expanded candidate library. It is deliberately stricter than selecting the largest in-sample IC.

## Research question

Can a point-in-time price/turnover signal add stable cross-sectional information for next-month CSI 300 constituent returns after industry neutralization and realistic turnover costs?

## Samples

- Discovery: 2020-01 through 2022-12.
- Internal validation: 2023-01 through 2024-12.
- Untouched confirmation: 2025-01 through 2026-07. This sample is opened only after candidates are frozen.

The previously reported 2023-2024 period has already been inspected and is therefore not described as a final holdout.

## Frozen search space

The code contains 41 directionally specified candidates in seven economic families: reversal, momentum/trend, low risk, lottery preference, return decomposition, liquidity/attention, and three predefined composites. No sign is flipped after observing an IC.

## Research gate

A candidate must satisfy all conditions:

1. Discovery mean monthly Spearman RankIC >= 0.015 across at least 30 months.
2. One-sided Newey-West/HAC mean-IC test survives Benjamini-Hochberg correction across all 41 candidates at FDR <= 10%.
3. Internal-validation mean RankIC >= 0.010 across at least 20 months.
4. Calendar-year mean IC is positive in both 2023 and 2024, and in at least four of 2020-2024.
5. The internal-validation top-minus-bottom quintile return remains positive after 20 bp one-way trading costs.

## Confirmation gate

The frozen candidate must have at least 12 monthly observations, mean RankIC >= 0.010, positive mean IC in both 2025 and 2026-to-date, and positive mean net quintile spread after the same cost model. The confirmation set is one-shot: a failure cannot be repaired by changing the signal and reusing the same period as if it remained untouched.

## Known limitations

- The project does not have point-in-time free-float market capitalization, so the screen does not size-neutralize.
- Industry labels are aligned from the locally licensed Wind history and are used only as controls.
- The long-short diagnostic is not directly investable in a long-only mandate; it measures factor separation.
- Monthly observations are serially dependent, so discovery inference uses a HAC standard error with three lags.
- This is observational return predictability, not a causal claim and not investment advice.
