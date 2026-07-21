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
    parser = argparse.ArgumentParser(description="One-shot structural factor holdout confirmation.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", default="reports/structural_factor_confirmation")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    selection_path = Path(arguments.selection)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    candidate = selection.get("selected_candidate")
    if not candidate:
        raise RuntimeError("The research screen did not select a structural candidate.")

    panel = make_month_end_panel(compute_structural_candidates(pd.read_parquet(data_path)))
    # Start in 2020 so January 2025 turnover is measured against December 2024 holdings.
    monthly = buffered_long_only_returns(panel, candidate)
    monthly = monthly[monthly["date"].between("2020-01-01", "2026-05-31")].copy()
    holdout = monthly[monthly["date"].between("2025-01-01", "2026-05-31")].copy()
    yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
        mean_rank_ic=("rank_ic", "mean"),
        mean_net_active_return=("net_active_return", "mean"),
        months=("rank_ic", "count"),
    )
    combined_t, combined_p = _hac_mean_test(monthly["rank_ic"])
    holdout_net_mean = float(holdout["net_active_return"].mean())
    holdout_net_std = float(holdout["net_active_return"].std(ddof=1))
    holdout_net_ir = (
        holdout_net_mean / holdout_net_std * np.sqrt(12.0)
        if holdout_net_std > 0.0 else np.nan
    )
    recent_positive = bool((yearly.reindex([2025, 2026])["mean_rank_ic"] > 0.0).all())
    positive_years = int((yearly["mean_rank_ic"] > 0.0).sum())
    passed = (
        len(holdout) >= 17
        and holdout["rank_ic"].mean() >= 0.010
        and recent_positive
        and holdout_net_mean > 0.0
        and holdout_net_ir >= 0.0
        and combined_p <= 0.05
        and positive_years >= 6
    )
    result = {
        "candidate": candidate,
        "status": "PASS" if passed else "FAIL",
        "holdout_opened_once": True,
        "holdout_months": len(holdout),
        "holdout_mean_rank_ic": float(holdout["rank_ic"].mean()),
        "holdout_rank_icir": float(
            holdout["rank_ic"].mean() / holdout["rank_ic"].std(ddof=1)
        ),
        "holdout_mean_gross_active_return": float(holdout["gross_active_return"].mean()),
        "holdout_mean_net_active_return": holdout_net_mean,
        "holdout_annualized_net_active_return": holdout_net_mean * 12.0,
        "holdout_net_information_ratio": holdout_net_ir,
        "holdout_mean_traded_notional": float(holdout["traded_notional"].mean()),
        "recent_years_positive": recent_positive,
        "combined_months": len(monthly),
        "combined_mean_rank_ic": float(monthly["rank_ic"].mean()),
        "combined_hac_t": combined_t,
        "combined_hac_p_one_sided": combined_p,
        "combined_positive_ic_years": positive_years,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_holdout_months": 17,
            "holdout_mean_rank_ic_min": 0.010,
            "require_2025_and_2026_positive_ic": True,
            "holdout_mean_net_active_return_min": 0.0,
            "holdout_net_information_ratio_min": 0.0,
            "combined_hac_p_one_sided_max": 0.05,
            "combined_positive_ic_years_min": 6,
        },
    }
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(output / "holdout_monthly_results.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(output / "combined_yearly_results.csv", encoding="utf-8-sig")
    (output / "confirmation_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(yearly.to_string())


if __name__ == "__main__":
    main()
