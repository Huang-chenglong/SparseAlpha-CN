from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparsealpha.factor_mining import _hac_mean_test, _mad_winsorize
from sparsealpha.structural_factors import (
    buffered_long_only_returns, compute_structural_candidates, make_month_end_panel,
)


def _build_composite(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.sort_values(["asset", "date"]).copy()
    safe_close = frame["close"].where(frame["close"].gt(0.0))
    frame["rev_3_raw"] = -safe_close.groupby(frame["asset"], sort=False).pct_change(
        3, fill_method=None
    )
    panel = make_month_end_panel(compute_structural_candidates(frame))
    pieces = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        values = cross_section["rev_3_raw"].replace([np.inf, -np.inf], np.nan)
        valid = values.notna()
        normalized = pd.Series(np.nan, index=cross_section.index, dtype=float)
        if valid.sum() >= 30:
            winsorized = _mad_winsorize(values[valid])
            scale = float(winsorized.std(ddof=0))
            normalized.loc[valid] = (
                (winsorized - winsorized.mean()) / scale if scale > 1e-12 else 0.0
            )
        cross_section["rev_3"] = normalized
        cross_section["turnover_reversal_composite"] = 0.5 * (
            cross_section["low_turnover_20"] + cross_section["rev_3"]
        )
        pieces.append(cross_section)
    return pd.concat(pieces, ignore_index=True).sort_values(["date", "asset"])


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot turnover-reversal stress test.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="reports/turnover_reversal_composite")
    arguments = parser.parse_args()

    data_path = Path(arguments.data)
    panel = _build_composite(pd.read_parquet(data_path))
    panel = panel[panel["date"].between("2025-01-01", "2026-05-31")].copy()
    monthly = buffered_long_only_returns(
        panel, "turnover_reversal_composite", holdings=60,
        retention_percentile=0.60, cost_bps_one_way=20.0,
    )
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
    passed = (
        len(monthly) >= 17
        and monthly["rank_ic"].mean() >= 0.015
        and p_value <= 0.10
        and recent_positive
        and net_mean > 0.0
        and net_ir >= 0.30
    )
    result = {
        "candidate": "turnover_reversal_composite",
        "formula": "0.5 * z(low_turnover_20) + 0.5 * z(rev_3)",
        "status": "PASS" if passed else "FAIL",
        "adaptive_hypothesis": True,
        "months": len(monthly),
        "mean_rank_ic": float(monthly["rank_ic"].mean()),
        "rank_icir": float(monthly["rank_ic"].mean() / monthly["rank_ic"].std(ddof=1)),
        "hac_t": statistic,
        "hac_p_one_sided": p_value,
        "recent_years_positive": recent_positive,
        "mean_gross_active_return": float(monthly["gross_active_return"].mean()),
        "mean_net_active_return": net_mean,
        "annualized_net_active_return": net_mean * 12.0,
        "net_information_ratio": net_ir,
        "mean_traded_notional": float(monthly["traded_notional"].mean()),
        "holdings": 60,
        "retention_percentile": 0.60,
        "cost_bps_one_way": 20.0,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "gate": {
            "minimum_months": 17,
            "mean_rank_ic_min": 0.015,
            "hac_p_one_sided_max": 0.10,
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
