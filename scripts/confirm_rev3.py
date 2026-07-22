from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparsealpha.factor_mining import _hac_mean_test, _mad_winsorize


def _month_end_panel(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.sort_values(["asset", "date"]).copy()
    frame["safe_close"] = frame["close"].where(frame["close"] > 0.0)
    frame["safe_open"] = frame["open"].where(frame["open"] > 0.0)
    grouped = frame.groupby("asset", sort=False)
    frame["rev_3"] = -grouped["safe_close"].pct_change(3, fill_method=None)
    frame["future_return_20"] = (
        grouped["safe_open"].shift(-21) / grouped["safe_open"].shift(-1) - 1.0
    )
    eligible = (
        frame["is_member"].fillna(False).astype(bool)
        & frame["tradestatus"].fillna(0).eq(1)
        & frame["is_st"].fillna(1).eq(0)
    )
    eligible_return = frame["future_return_20"].where(eligible)
    frame["label"] = eligible_return - eligible_return.groupby(frame["date"]).transform("mean")
    eligible_frame = frame.loc[eligible].copy()
    last_dates = eligible_frame.groupby(eligible_frame["date"].dt.to_period("M"))["date"].max()
    panel = eligible_frame[eligible_frame["date"].isin(last_dates.to_numpy())].copy()
    panel["industry"] = panel["industry"].astype("string").fillna("UNKNOWN")
    output: list[pd.DataFrame] = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        valid = cross_section["rev_3"].notna()
        industries = pd.get_dummies(cross_section["industry"], drop_first=True, dtype=float)
        design = np.column_stack([np.ones(len(cross_section)), industries.to_numpy()])
        values = _mad_winsorize(cross_section.loc[valid, "rev_3"])
        coefficients = np.linalg.lstsq(design[valid], values.to_numpy(), rcond=None)[0]
        residual = values.to_numpy() - design[valid] @ coefficients
        scale = float(np.std(residual, ddof=0))
        cross_section.loc[valid, "rev_3"] = residual / scale if scale > 1e-12 else 0.0
        output.append(cross_section)
    return pd.concat(output, ignore_index=True).sort_values(["date", "asset"])


def _monthly_results(panel: pd.DataFrame, cost_bps_one_way: float) -> pd.DataFrame:
    previous = pd.Series(dtype=float)
    records: list[dict[str, object]] = []
    for date, cross_section in panel.groupby("date", sort=True):
        valid = cross_section[["asset", "rev_3", "label", "future_return_20"]].dropna()
        if len(valid) < 50:
            continue
        rank_ic = valid["rev_3"].corr(valid["label"], method="spearman")
        ranks = valid["rev_3"].rank(method="first", pct=True)
        long_assets = valid.loc[ranks > 0.8, "asset"]
        short_assets = valid.loc[ranks <= 0.2, "asset"]
        weights = pd.concat([
            pd.Series(1.0 / len(long_assets), index=long_assets.to_numpy()),
            pd.Series(-1.0 / len(short_assets), index=short_assets.to_numpy()),
        ])
        returns = valid.set_index("asset")["future_return_20"]
        gross = float(weights.mul(returns.reindex(weights.index)).sum())
        universe = previous.index.union(weights.index)
        traded_notional = float(
            weights.reindex(universe, fill_value=0.0)
            .sub(previous.reindex(universe, fill_value=0.0)).abs().sum()
        )
        cost = cost_bps_one_way / 10_000.0 * traded_notional
        records.append({
            "date": date, "assets": len(valid), "rank_ic": rank_ic,
            "gross_return": gross, "traded_notional": traded_notional,
            "cost": cost, "net_return": gross - cost,
        })
        previous = weights
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot confirmation of the frozen rev_3 factor.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/rev3_confirmation")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-05-31")
    parser.add_argument("--cost-bps-one-way", type=float, default=20.0)
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(data_path)
    panel = _month_end_panel(prices)
    monthly = _monthly_results(panel, arguments.cost_bps_one_way)
    monthly = monthly[monthly["date"].between(arguments.start, arguments.end)].copy()
    statistic, p_value = _hac_mean_test(monthly["rank_ic"])
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"),
        mean_net_return=("net_return", "mean"),
        months=("rank_ic", "count"),
    )
    years_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    result = {
        "candidate": "rev_3",
        "status": "PASS" if (
            len(monthly) >= 12 and monthly["rank_ic"].mean() >= 0.010
            and p_value <= 0.10 and years_positive and monthly["net_return"].mean() > 0.0
        ) else "FAIL",
        "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic,
        "hac_p_one_sided": p_value,
        "years_positive": years_positive,
        "mean_gross_long_short_return": float(monthly["gross_return"].mean()),
        "mean_net_long_short_return": float(monthly["net_return"].mean()),
        "cost_bps_one_way": arguments.cost_bps_one_way,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_months": 12, "mean_rank_ic_min": 0.010,
            "hac_p_one_sided_max": 0.10, "require_2025_and_2026_positive": True,
            "mean_net_long_short_return_min": 0.0,
        },
    }
    monthly.to_csv(output / "monthly_results.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(output / "yearly_results.csv", encoding="utf-8-sig")
    (output / "confirmation_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(yearly.to_string())


if __name__ == "__main__":
    main()
