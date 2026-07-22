from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from confirm_low_skew_60 import _build_panel
from sparsealpha.factor_mining import _hac_mean_test


def _monthly_results(
    panel: pd.DataFrame,
    *,
    holdings: int = 100,
    retention_percentile: float = 0.60,
    cost_bps_one_way: float = 20.0,
) -> pd.DataFrame:
    previous = pd.Series(dtype=float)
    records: list[dict[str, object]] = []
    for date, cross_section in panel.groupby("date", sort=True):
        valid = cross_section[["asset", "low_skew_60", "label", "future_return_20"]].dropna()
        if len(valid) < holdings * 2:
            continue
        valid = valid.set_index("asset", drop=False)
        ranks = valid["low_skew_60"].rank(method="first", pct=True)
        retained = [
            asset for asset in previous.index
            if asset in valid.index and ranks.loc[asset] >= retention_percentile
        ]
        fill = (
            valid.loc[~valid.index.isin(retained)]
            .sort_values("low_skew_60", ascending=False)
            .head(holdings - len(retained))["asset"].tolist()
        )
        selected = retained + fill
        weights = pd.Series(1.0 / len(selected), index=selected)
        universe = previous.index.union(weights.index)
        traded_notional = float(
            weights.reindex(universe, fill_value=0.0)
            .sub(previous.reindex(universe, fill_value=0.0)).abs().sum()
        )
        portfolio_return = float(
            weights.mul(valid["future_return_20"].reindex(weights.index)).sum()
        )
        benchmark_return = float(valid["future_return_20"].mean())
        gross_active = portfolio_return - benchmark_return
        cost = cost_bps_one_way / 10_000.0 * traded_notional
        records.append({
            "date": date,
            "assets": len(valid),
            "holdings": len(selected),
            "rank_ic": valid["low_skew_60"].corr(valid["label"], method="spearman"),
            "portfolio_return": portfolio_return,
            "benchmark_return": benchmark_return,
            "gross_active_return": gross_active,
            "traded_notional": traded_notional,
            "cost": cost,
            "net_active_return": gross_active - cost,
        })
        previous = weights
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Confirm buffered long-only low_skew_60.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/low_skew_long_only_confirmation")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-05-31")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    monthly = _monthly_results(_build_panel(pd.read_parquet(data_path)))
    monthly = monthly[monthly["date"].between(arguments.start, arguments.end)].copy()
    statistic, p_value = _hac_mean_test(monthly["rank_ic"])
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"),
        mean_net_active_return=("net_active_return", "mean"),
        months=("rank_ic", "count"),
    )
    positive_ic_years = int((yearly["mean_rank_ic"] > 0.0).sum())
    recent_ic_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    net_mean = float(monthly["net_active_return"].mean())
    net_std = float(monthly["net_active_return"].std(ddof=1))
    net_information_ratio = net_mean / net_std * np.sqrt(12.0) if net_std > 0.0 else np.nan
    passed = (
        len(monthly) >= 70 and monthly["rank_ic"].mean() >= 0.015 and p_value <= 0.05
        and positive_ic_years >= 5 and recent_ic_positive
        and net_mean > 0.0 and net_information_ratio >= 0.50
    )
    result = {
        "candidate": "low_skew_60", "portfolio": "buffered long-only top 100 of 500",
        "universe": "liquid ex-index stable-hash bucket B",
        "status": "PASS" if passed else "FAIL", "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic, "hac_p_one_sided": p_value,
        "positive_ic_years": positive_ic_years, "recent_ic_positive": recent_ic_positive,
        "mean_gross_active_return": float(monthly["gross_active_return"].mean()),
        "mean_net_active_return": net_mean,
        "annualized_net_active_return": net_mean * 12.0,
        "net_information_ratio": net_information_ratio,
        "mean_traded_notional": float(monthly["traded_notional"].mean()),
        "holdings": 100, "retention_percentile": 0.60, "cost_bps_one_way": 20.0,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_months": 70, "mean_rank_ic_min": 0.015,
            "hac_p_one_sided_max": 0.05, "positive_ic_years_min": 5,
            "require_2025_and_2026_positive_ic": True,
            "mean_net_active_return_min": 0.0, "net_information_ratio_min": 0.50,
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
