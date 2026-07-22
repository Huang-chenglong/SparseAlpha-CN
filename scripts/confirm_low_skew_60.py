from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from confirm_low_vol_60 import _monthly_results as _low_vol_monthly_results
from sparsealpha.factor_mining import _hac_mean_test, _mad_winsorize


def _build_panel(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.sort_values(["asset", "date"]).copy()
    frame["safe_close"] = frame["close"].where(frame["close"] > 0.0)
    frame["safe_open"] = frame["open"].where(frame["open"] > 0.0)
    grouped = frame.groupby("asset", sort=False)
    frame["ret_1"] = grouped["safe_close"].pct_change(fill_method=None)
    frame["low_skew_60"] = -(
        frame.groupby("asset", sort=False)["ret_1"]
        .rolling(60, min_periods=30).skew().reset_index(level=0, drop=True)
    )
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
    normalized: list[pd.DataFrame] = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        valid = cross_section["low_skew_60"].notna()
        values = _mad_winsorize(cross_section.loc[valid, "low_skew_60"])
        scale = float(values.std(ddof=0))
        cross_section.loc[valid, "low_skew_60"] = (
            (values - values.mean()) / scale if scale > 1e-12 else 0.0
        )
        normalized.append(cross_section)
    return pd.concat(normalized, ignore_index=True).sort_values(["date", "asset"])


def _monthly_results(panel: pd.DataFrame, cost_bps_one_way: float) -> pd.DataFrame:
    renamed = panel.rename(columns={"low_skew_60": "low_vol_60"})
    return _low_vol_monthly_results(renamed, cost_bps_one_way)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot confirmation of low_skew_60.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/low_skew_60_confirmation")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-05-31")
    parser.add_argument("--cost-bps-one-way", type=float, default=20.0)
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    monthly = _monthly_results(_build_panel(pd.read_parquet(data_path)), arguments.cost_bps_one_way)
    monthly = monthly[monthly["date"].between(arguments.start, arguments.end)].copy()
    statistic, p_value = _hac_mean_test(monthly["rank_ic"])
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"), mean_net_return=("net_return", "mean"),
        months=("rank_ic", "count"),
    )
    positive_years = int((yearly["mean_rank_ic"] > 0.0).sum())
    recent_years_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    passed = (
        len(monthly) >= 70 and monthly["rank_ic"].mean() >= 0.015 and p_value <= 0.05
        and positive_years >= 5 and recent_years_positive and monthly["net_return"].mean() > 0.0
    )
    result = {
        "candidate": "low_skew_60", "universe": "liquid ex-index bucket A",
        "status": "PASS" if passed else "FAIL", "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic, "hac_p_one_sided": p_value,
        "positive_years": positive_years, "recent_years_positive": recent_years_positive,
        "mean_gross_long_short_return": float(monthly["gross_return"].mean()),
        "mean_net_long_short_return": float(monthly["net_return"].mean()),
        "cost_bps_one_way": arguments.cost_bps_one_way,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_months": 70, "mean_rank_ic_min": 0.015,
            "hac_p_one_sided_max": 0.05, "positive_years_min": 5,
            "require_2025_and_2026_positive": True,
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
