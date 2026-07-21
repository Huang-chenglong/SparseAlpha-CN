from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from sparsealpha.structural_factors import (
    CANDIDATE_COLUMNS, compute_structural_candidates, evaluate_structural_candidates,
    make_month_end_panel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen TDX structure factor screen.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/structural_factor_mining")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    daily = compute_structural_candidates(pd.read_parquet(data_path))
    panel = make_month_end_panel(daily)
    # The holdout remains unopened: no 2025-2026 metric is passed to evaluation or saved.
    research = panel[panel["date"].between("2020-01-01", "2024-12-31")].copy()
    summary, yearly, monthly = evaluate_structural_candidates(research)
    passed = summary.loc[summary["passes_research_gate"], "candidate"].tolist()
    selected = passed[0] if passed else None
    summary.to_csv(output / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(output / "yearly_results.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(output / "monthly_results.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "experiment_id": "structural-factor-mining-v1",
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "candidate_count": len(CANDIDATE_COLUMNS),
        "candidates": CANDIDATE_COLUMNS,
        "research_end": "2024-12-31",
        "holdout_opened": False,
        "passed_candidates": passed,
        "selected_candidate": selected,
        "tie_break": "validation net IR, validation mean IC, candidate name",
    }
    (output / "selection.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
