from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparsealpha.factor_mining import _hac_mean_test
from sparsealpha.structural_factors import (
    buffered_long_only_returns, compute_structural_candidates, make_month_end_panel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot bucket-B turnover confirmation.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", default="reports/turnover_bucket_b_confirmation")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    selection_path = Path(arguments.selection)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    candidate = selection.get("selected_candidate")
    if candidate not in {"low_turnover_20", "low_turnover_60"}:
        raise RuntimeError(f"Unexpected bucket-A selection: {candidate!r}")

    panel = make_month_end_panel(compute_structural_candidates(pd.read_parquet(data_path)))
    panel = panel[panel["date"].between("2020-01-01", "2026-05-31")].copy()
    monthly = buffered_long_only_returns(panel, candidate)
    statistic, p_value = _hac_mean_test(monthly["rank_ic"])
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"),
        mean_net_active_return=("net_active_return", "mean"),
        months=("rank_ic", "count"),
    )
    net_mean = float(monthly["net_active_return"].mean())
    net_std = float(monthly["net_active_return"].std(ddof=1))
    net_ir = net_mean / net_std * np.sqrt(12.0) if net_std > 0.0 else np.nan
    recent_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    positive_years = int((yearly["mean_rank_ic"] > 0.0).sum())
    passed = (
        len(monthly) >= 75
        and monthly["rank_ic"].mean() >= 0.020
        and p_value <= 0.05
        and positive_years >= 6
        and recent_positive
        and net_mean > 0.0
        and net_ir >= 0.30
    )
    result = {
        "candidate": candidate,
        "status": "PASS" if passed else "FAIL",
        "universe": "liquid ex-index stable-hash bucket B",
        "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic,
        "hac_p_one_sided": p_value,
        "positive_ic_years": positive_years,
        "recent_years_positive": recent_positive,
        "mean_gross_active_return": float(monthly["gross_active_return"].mean()),
        "mean_net_active_return": net_mean,
        "annualized_net_active_return": net_mean * 12.0,
        "net_information_ratio": net_ir,
        "mean_traded_notional": float(monthly["traded_notional"].mean()),
        "cost_bps_one_way": 20.0,
        "holdings": 100,
        "retention_percentile": 0.60,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_months": 75,
            "mean_rank_ic_min": 0.020,
            "hac_p_one_sided_max": 0.05,
            "positive_ic_years_min": 6,
            "require_2025_and_2026_positive_ic": True,
            "mean_net_active_return_min": 0.0,
            "net_information_ratio_min": 0.30,
        },
    }
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(output / "monthly_results.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(output / "yearly_results.csv", encoding="utf-8-sig")
    (output / "confirmation_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(yearly.to_string())


if __name__ == "__main__":
    main()
