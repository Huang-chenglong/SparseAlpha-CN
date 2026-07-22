from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from confirm_rev3 import _month_end_panel, _monthly_results
from sparsealpha.factor_mining import _hac_mean_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Second and final sequential CSI 500 factor test.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/rev3_csi500_confirmation")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-05-31")
    parser.add_argument("--cost-bps-one-way", type=float, default=20.0)
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    panel = _month_end_panel(pd.read_parquet(data_path))
    monthly = _monthly_results(panel, arguments.cost_bps_one_way)
    monthly = monthly[monthly["date"].between(arguments.start, arguments.end)].copy()
    statistic, p_value = _hac_mean_test(monthly["rank_ic"])
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"), mean_net_return=("net_return", "mean"),
        months=("rank_ic", "count"),
    )
    positive_years = int((yearly["mean_rank_ic"] > 0.0).sum())
    recent_years_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    passed = (
        len(monthly) >= 70 and monthly["rank_ic"].mean() >= 0.015 and p_value <= 0.025
        and positive_years >= 5 and recent_years_positive and monthly["net_return"].mean() > 0.0
    )
    result = {
        "candidate": "rev_3", "universe": "CSI 500",
        "status": "PASS" if passed else "FAIL", "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic, "hac_p_one_sided": p_value,
        "positive_years": positive_years, "recent_years_positive": recent_years_positive,
        "mean_gross_long_short_return": float(monthly["gross_return"].mean()),
        "mean_net_long_short_return": float(monthly["net_return"].mean()),
        "cost_bps_one_way": arguments.cost_bps_one_way,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "sequential_test_number": 2,
        "gate": {
            "minimum_months": 70, "mean_rank_ic_min": 0.015,
            "bonferroni_hac_p_one_sided_max": 0.025, "positive_years_min": 5,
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
