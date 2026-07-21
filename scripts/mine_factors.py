from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from sparsealpha.factor_mining import (
    CANDIDATE_COLUMNS, compute_candidate_factors, evaluate_candidates,
    make_month_end_candidate_panel,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the preregistered SparseAlpha factor screen.")
    parser.add_argument("--data", required=True, help="Point-in-time daily parquet input.")
    parser.add_argument("--output", default="reports/factor_mining")
    parser.add_argument("--discovery-start", default="2020-01-01")
    parser.add_argument("--discovery-end", default="2022-12-31")
    parser.add_argument("--validation-start", default="2023-01-01")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument("--cost-bps-one-way", type=float, default=20.0)
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(data_path)
    daily = compute_candidate_factors(prices)
    panel = make_month_end_candidate_panel(daily)
    summary, yearly, monthly, spreads = evaluate_candidates(
        panel, discovery_start=arguments.discovery_start, discovery_end=arguments.discovery_end,
        validation_start=arguments.validation_start, validation_end=arguments.validation_end,
        cost_bps_one_way=arguments.cost_bps_one_way,
    )
    summary.to_csv(output / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(output / "yearly_rank_ic.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(output / "monthly_rank_ic.csv", index=False, encoding="utf-8-sig")
    spreads.to_csv(output / "long_short_returns.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "data_path": str(data_path), "data_sha256": _sha256(data_path),
        "candidate_count": len(CANDIDATE_COLUMNS), "candidates": CANDIDATE_COLUMNS,
        "discovery": [arguments.discovery_start, arguments.discovery_end],
        "validation": [arguments.validation_start, arguments.validation_end],
        "cost_bps_one_way": arguments.cost_bps_one_way,
        "research_gate": {
            "discovery_mean_rank_ic_min": 0.015, "discovery_bh_fdr_max": 0.10,
            "validation_mean_rank_ic_min": 0.010, "positive_years_min": 4,
            "validation_years_must_both_be_positive": True,
            "validation_net_long_short_mean_must_be_positive": True,
        },
        "passed_candidates": summary.loc[summary["passes_research_gate"], "candidate"].tolist(),
    }
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.head(15).to_string(index=False))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
