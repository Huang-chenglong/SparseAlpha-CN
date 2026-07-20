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
- The test interval is evaluated after the model specification is fixed.
- Signals use information available no later than the signal close.
- Returns begin at the following open.
- Backtests include one-way turnover and configurable basis-point costs.
- Synthetic demo performance is labelled explicitly and must not be copied into a resume.
- A negative empirical result is reported rather than hidden.

The tests include a future-data mutation check: changing prices after a cutoff must not alter factors computed before that cutoff.

## Repository layout

```text
configs/              experiment configuration
data/sample/          non-proprietary schema examples
src/sparsealpha/      data, factors, model, optimizer, backtest, reporting
tests/                leakage, optimizer, and end-to-end tests
reports/              generated and git-ignored artifacts
```

## Planned real-data extensions

- Qlib Alpha158 adapter and historical CSI 300 membership loader;
- point-in-time EP, BP, ROE, profitability, investment, and accrual factors;
- expanding-window yearly retraining;
- 20/40/60-day forecasts for receding-horizon multi-period optimization;
- block-bootstrap confidence intervals and transaction-cost sensitivity tables.

## License and disclaimer

Code is released under the MIT License. This repository is for research and education only and is not investment advice.

