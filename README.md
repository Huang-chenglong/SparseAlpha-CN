# SparseAlpha-CN

SparseAlpha-CN is a reproducible research project for cross-sectional A-share factor modelling and long-only sparse portfolio construction. It combines point-in-time feature engineering, Ridge/LightGBM return ranking, Ledoit-Wolf risk estimation, L1 turnover control, and SCAD sparse holdings solved with an MM/LLA procedure.

> The bundled demo uses deterministic synthetic data. Its performance is an engineering smoke test, not evidence of investable returns. Licensed Wind, Huazheng, or other proprietary data are never included in this repository.

## Research questions

1. Do interpretable price, risk, liquidity, and lagged ESG factors rank future 20-day excess returns out of sample?
2. Does SCAD remove small residual positions more effectively than an ordinary mean-variance portfolio?
3. How much of any gross improvement survives L1 turnover control and explicit transaction costs?
4. Can a portfolio maintain an ESG score at least as high as its eligible-universe benchmark without excessive performance loss?

## Why L1 is used for turnover

For a long-only, fully invested single-period portfolio, `||w||_1 = 1` for every feasible portfolio. A plain L1 penalty on holdings is therefore constant and cannot create sparsity. This project uses:

- SCAD on holdings to encourage sparse positions;
- L1 on `w - w_pretrade` to control turnover;
- mean-variance and Top-K portfolios as transparent baselines.

This distinction is important when interpreting the optimization results.

## Pipeline

```text
point-in-time OHLCV + lagged ESG
              |
              v
monthly cross-sectional factors
              |
              v
train / validation / locked test split
              |
              v
Ridge or LightGBM predicted excess returns
              |
              v
Top-K / MV / MV+L1-turnover / SCAD+L1 / SCAD+ESG
              |
              v
cost-aware out-of-sample report
```

The demo factors are:

- 5-day reversal;
- 20-to-5-day and 60-to-5-day momentum;
- 20-day volatility and downside volatility;
- 60-day current drawdown;
- 20-day Amihud illiquidity;
- volume surprise;
- industry-relative ESG level;
- 252-day ESG change.

Each monthly cross-section is MAD winsorized, neutralized against log market capitalization and industry dummies, and standardized. The prediction label starts at the next open and measures the following 20-business-day return relative to the contemporaneous equal-weight universe.

## Quick start

Python 3.10 or newer is required.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
sparsealpha --config configs/demo.yaml
pytest
```

The first run creates an ignored synthetic dataset under `data/demo/`. Outputs are written to `reports/`:

- `report.html`;
- `summary.csv`;
- `monthly_returns.csv`;
- `weights.csv`;
- `predictions.csv`;
- `optimizer_diagnostics.csv`;
- `model_metadata.json`;
- `equity_curves.png`.

## Using external data

Supply a Parquet file with one row per date and asset:

| Column | Meaning |
|---|---|
| `date` | Trading date |
| `asset` | Stable security identifier |
| `open`, `high`, `low`, `close` | Consistently adjusted prices |
| `volume`, `amount` | Trading volume and amount |
| `industry` | Point-in-time industry label |
| `esg_score` | ESG score available on that date |
| `market_cap` | Point-in-time market capitalization |

Set `data.path` in a new YAML configuration and set `generate_if_missing: false`.

ESG and accounting records must be aligned by their actual availability date. If an exact ESG publication date is unavailable, use a documented conservative lag. Do not align annual ESG values to the fiscal year-end and expose them before publication.

Historical index membership should be applied before constructing the Parquet file. Using today's CSI 300 constituents throughout history creates survivorship bias.

### Reproducible CSI 300 + Wind build

The repository includes a local-only real-data adapter. It downloads monthly historical CSI 300 membership from BaoStock, downloads qfq OHLCV from AkShare's Tencent endpoint, and backward-as-of joins each Wind ESG observation from its actual rating date. Licensed Wind rows and generated market data stay under ignored paths and are never committed.

```bash
python -m pip install -e ".[dev,real-data]"
python scripts/build_real_data.py \
  --wind-file "D:/path/to/wind_esg_2018_2024.xlsx" \
  --workers 8
sparsealpha --config configs/real.example.yaml
```

If a local TongdaXin installation contains complete standard `.day` files, enrich the panel
with actual trading volume and amount while retaining Tencent qfq OHLC prices:

```bash
python scripts/enrich_tdx_data.py \
  --tdx-root "D:/path/to/tongdaxin/vipdoc"
sparsealpha --config configs/real.tdx.example.yaml
```

The enrichment labels every row as `tdx_actual` or `tencent_estimate`. The Amihud feature
uses only actual TongdaXin amounts when these labels are present; unavailable securities are
cross-sectionally median-filled during the existing monthly factor preprocessing instead of
mixing estimated and actual turnover measurements.

The downloader caches every membership month and every asset independently under `data/cache/`, so an interrupted run resumes without redownloading completed files. A provider failure is written to `download_errors.json` and stops the build; it is not silently retried. Pass `--refresh-membership` or `--refresh-prices` only when an intentional source refresh is required.

Real-data conventions and known limitations:

- Membership is sampled at each calendar month-end through `query_hs300_stocks`; the response's own update date is retained for audit.
- Wind ESG and industry values become available only on `评级日期`; no same-year backfill is allowed.
- Base prices are Tencent qfq OHLCV. Without optional TongdaXin enrichment, the adapter approximates traded value as `volume * close` for the Amihud feature.
- The optional TongdaXin adapter preserves qfq OHLC, replaces volume and amount only on exact date/security matches, and explicitly records fallback rows rather than silently mixing sources.
- This source does not expose a trustworthy point-in-time market cap. The real configuration therefore disables size neutralization instead of inventing a size series.
- A stock must be an index member, have a bar on the common month-end, be non-ST under the latest available Wind record, and have an available ESG score to enter that month's eligible universe.
- The benchmark is an equal-weight eligible-universe benchmark, not the official float-cap-weighted CSI 300 index.

## Optimizer

The SCAD strategy solves

```text
min_w  gamma/2 * w' Sigma w - mu' w
       + sum_i p_SCAD(w_i; lambda, a)
       + tau * ||w - w_pretrade||_1

s.t.   sum(w) = 1
       0 <= w_i <= max_weight
       w' ESG >= benchmark ESG          (ESG variant only)
```

SCAD is handled by local linear approximation. Each MM iteration converts the holding penalty into a weighted linear term and solves the resulting convex problem with CVXPY. The implementation records solver status, MM iterations, objective value, and feasibility residual for every rebalance.

## Experimental discipline

- Hyperparameters are selected on the validation interval only.
- A configurable validation RankIC gate marks weak models `REJECT`; rejected backtests remain diagnostic and are not presented as deployable strategies.
- The test interval is evaluated after the model specification is fixed.
- Signals use information available no later than the signal close.
- Returns begin at the following open.
- Backtests include one-way turnover and configurable basis-point costs.
- Synthetic demo performance is labelled explicitly and must not be copied into a resume.
- A negative empirical result is reported rather than hidden.

The tests include a future-data mutation check: changing prices after a cutoff must not alter factors computed before that cutoff.

The verified local TongdaXin turnover enrichment and its negative model comparison are documented
in [`docs/tdx_enrichment_experiment.md`](docs/tdx_enrichment_experiment.md).

## Reproducible factor mining

The expanded price/turnover search is preregistered in
[`configs/factor_mining.yaml`](configs/factor_mining.yaml) and documented in
[`docs/factor_mining_protocol.md`](docs/factor_mining_protocol.md). Run the complete
41-candidate screen with:

```bash
python scripts/mine_factors.py \
  --data data/real/csi300_wind_tdx_2020_2024.parquet \
  --output reports/factor_mining
```

The command writes every candidate result, annual IC, monthly IC, net long-short
return and the input-data SHA-256. It does not silently retain only the winner.

### Research-validated local-TDX factor

The completed search found `low_turnover_20`, defined as the negative log of trailing
20-day mean share turnover. Turnover uses local TongdaXin daily volume divided by
point-in-time free-float shares decoded from local `gbbq` category 5/9 events.

The follow-up attribution test uses point-in-time float market cap and effective-date
Shenwan level-1 history. It residualizes the factor against linear and squared log float
market cap plus industry fixed effects, then projects the portfolio onto explicit size
and industry constraints. Returns use Tencent hfq opens on a shared market calendar,
with disclosed rules for suspensions.

| Universe | Raw RankIC | Size + industry neutral RankIC | Constrained net active/month | Constrained net IR |
|---|---:|---:|---:|---:|
| Hash bucket A, 2020–2024 | 0.1155 | 0.1160 | +0.491% | 0.864 |
| Hash bucket B, 2020–May 2026 | 0.1050 | 0.1030 | +0.076% | 0.136 |

The raw score was positively exposed to large caps (mean Pearson size correlation 0.62
and 0.57), not small caps. Full neutralization reduced linear size and industry-mean
exposure to numerical zero while preserving 0.10–0.12 RankIC. This is labelled
**independent factor evidence passed, deployment rejected**. Bucket B missed the frozen
constrained economic gate because early-2026 IC reversed sign and net IR was below 0.30.
The full
search trail, failed candidates, statistical controls, data audits, and reproduction
commands are in
[`docs/factor_mining_experiment.md`](docs/factor_mining_experiment.md). The point-in-time
structural protocol is in
[`docs/structural_factor_protocol.md`](docs/structural_factor_protocol.md), and the
complete neutralization record is in
[`docs/turnover_neutralization_experiment.md`](docs/turnover_neutralization_experiment.md).

A concise, accurate resume bullet is:

> Built a point-in-time A-share turnover factor from TongdaXin bars, historical share
> capital, and effective-date Shenwan industries; reproduced 0.10–0.12 monthly RankIC
> after nonlinear size and industry neutralization on two asset-disjoint universes,
> enforced portfolio exposure limits, and rejected deployment after a 2026 reversal.

## Repository layout

```text
configs/              experiment configuration
data/sample/          non-proprietary schema examples
src/sparsealpha/      data, factors, model, optimizer, backtest, reporting
tests/                leakage, optimizer, and end-to-end tests
reports/              generated and git-ignored artifacts
```

## Planned real-data extensions

- official index-weight benchmark and limit-up/down plus market-impact execution model;
- a separate point-in-time historical ST-status feed;
- point-in-time EP, BP, ROE, profitability, investment, and accrual factors;
- expanding-window yearly retraining;
- 20/40/60-day forecasts for receding-horizon multi-period optimization;
- block-bootstrap confidence intervals and transaction-cost sensitivity tables.

## License and disclaimer

Code is released under the MIT License. This repository is for research and education only and is not investment advice.
