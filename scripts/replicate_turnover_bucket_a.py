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


CANDIDATES = ["low_turnover_20", "low_turnover_60"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Replicate two prequalified turnover factors.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/turnover_bucket_a_replication")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    panel = make_month_end_panel(compute_structural_candidates(pd.read_parquet(data_path)))
    panel = panel[panel["date"].between("2020-01-01", "2024-12-31")].copy()
    monthly_frames = []
    rows = []
    yearly_rows = []
    for candidate in CANDIDATES:
        monthly = buffered_long_only_returns(panel, candidate)
        monthly_frames.append(monthly)
        statistic, p_value = _hac_mean_test(monthly["rank_ic"])
        yearly = monthly.assign(year=monthly["date"].dt.year).groupby("year").agg(
            mean_rank_ic=("rank_ic", "mean"),
            mean_net_active_return=("net_active_return", "mean"),
            months=("rank_ic", "count"),
        )
        for year, values in yearly.iterrows():
            yearly_rows.append({"candidate": candidate, "year": year, **values.to_dict()})
        net_mean = float(monthly["net_active_return"].mean())
        net_std = float(monthly["net_active_return"].std(ddof=1))
        net_ir = net_mean / net_std * np.sqrt(12.0) if net_std > 0.0 else np.nan
        recent_positive = bool((yearly.reindex([2023, 2024])["mean_rank_ic"] > 0.0).all())
        positive_years = int((yearly["mean_rank_ic"] > 0.0).sum())
        passed = (
            len(monthly) >= 58
            and monthly["rank_ic"].mean() >= 0.030
            and p_value <= 0.025
            and positive_years >= 4
            and recent_positive
            and net_mean > 0.0
            and net_ir >= 0.40
        )
        rows.append({
            "candidate": candidate,
            "status": "PASS" if passed else "FAIL",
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
        })
    summary = pd.DataFrame(rows).sort_values(
        ["status", "net_information_ratio", "mean_rank_ic", "candidate"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    passed = summary.loc[summary["status"].eq("PASS"), "candidate"].tolist()
    selected = passed[0] if passed else None
    result = {
        "experiment_id": "low-turnover-cross-universe-replication-v1",
        "universe": "liquid ex-index stable-hash bucket A",
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "candidates": CANDIDATES,
        "bonferroni_hac_p_max": 0.025,
        "passed_candidates": passed,
        "selected_candidate": selected,
        "bucket_b_opened": False,
    }
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yearly_rows).to_csv(
        output / "yearly_results.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(monthly_frames, ignore_index=True).to_csv(
        output / "monthly_results.csv", index=False, encoding="utf-8-sig"
    )
    (output / "selection.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
