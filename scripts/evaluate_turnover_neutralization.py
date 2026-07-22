from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparsealpha.adjusted_returns import (
    attach_market_calendar_returns,
    load_adjusted_open_cache,
)
from sparsealpha.factor_mining import _hac_mean_test
from sparsealpha.turnover_neutralization import (
    SCORE_COLUMNS,
    buffered_equal_weight_returns,
    build_turnover_neutralization_panel,
    constrained_neutral_portfolio_returns,
    score_exposure_diagnostics,
)


UNIVERSES = {
    "bucket_a": {
        "start": "2020-01-01",
        "end": "2024-12-31",
        "minimum_months": 58,
        "positive_years_min": 4,
    },
    "bucket_b": {
        "start": "2020-01-01",
        "end": "2026-05-31",
        "minimum_months": 75,
        "positive_years_min": 5,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize(
    monthly: pd.DataFrame,
    *,
    universe: str,
    score: str,
    minimum_months: int,
    positive_years_min: int,
    common_coverage: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    ic = monthly["rank_ic"].dropna()
    statistic, p_value = _hac_mean_test(ic)
    yearly = (
        monthly.assign(year=monthly["date"].dt.year)
        .groupby("year", observed=True)
        .agg(
            mean_rank_ic=("rank_ic", "mean"),
            mean_net_active_return=("net_active_return", "mean"),
            months=("rank_ic", "count"),
        )
        .reset_index()
    )
    positive_years = int(yearly["mean_rank_ic"].gt(0.0).sum())
    net = monthly["net_active_return"].dropna()
    net_std = float(net.std(ddof=1))
    net_mean = float(net.mean())
    summary: dict[str, object] = {
        "universe": universe,
        "score": score,
        "months": int(len(monthly)),
        "valid_ic_months": int(len(ic)),
        "valid_net_months": int(len(net)),
        "mean_rank_ic": float(ic.mean()),
        "rank_icir": float(ic.mean() / ic.std(ddof=1)),
        "hac_t": statistic,
        "hac_p_one_sided": p_value,
        "positive_ic_years": positive_years,
        "mean_gross_active_return": float(monthly["gross_active_return"].mean()),
        "mean_net_active_return": net_mean,
        "annualized_net_active_return": net_mean * 12.0,
        "net_information_ratio": (
            net_mean / net_std * np.sqrt(12.0) if net_std > 0.0 else np.nan
        ),
        "mean_traded_notional": float(monthly["traded_notional"].mean()),
        "minimum_return_coverage": float(monthly["return_coverage"].min()),
        "minimum_selected_return_coverage": (
            float(monthly["selected_return_coverage"].min())
            if "selected_return_coverage" in monthly
            else float(monthly["return_coverage"].min())
        ),
        "mean_common_sample_coverage": common_coverage,
        "minimum_months_gate": minimum_months,
        "positive_years_gate": positive_years_min,
    }
    return summary, yearly.assign(universe=universe, score=score)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen size/industry-neutral low-turnover robustness tests."
    )
    parser.add_argument("--bucket-a-data", required=True)
    parser.add_argument("--bucket-b-data", required=True)
    parser.add_argument("--industry-history", required=True)
    parser.add_argument("--hfq-cache", required=True)
    parser.add_argument(
        "--protocol", default="configs/turnover_neutralization.yaml"
    )
    parser.add_argument(
        "--output", default="reports/turnover_neutralization_robustness"
    )
    arguments = parser.parse_args()

    data_paths = {
        "bucket_a": Path(arguments.bucket_a_data),
        "bucket_b": Path(arguments.bucket_b_data),
    }
    industry_path = Path(arguments.industry_history)
    industry_history = pd.read_parquet(industry_path)
    protocol_path = Path(arguments.protocol)
    hfq_manifest_path = Path(arguments.hfq_cache) / "manifest.json"
    hfq_manifest = json.loads(hfq_manifest_path.read_text(encoding="utf-8"))
    if hfq_manifest.get("source") != "Tencent hfq daily endpoint":
        raise ValueError("The adjusted-price cache manifest is not Tencent hfq data.")
    industry_manifest_path = industry_path.with_suffix(".manifest.json")
    industry_source_manifest = (
        json.loads(industry_manifest_path.read_text(encoding="utf-8"))
        if industry_manifest_path.exists()
        else {}
    )
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    yearly_frames: list[pd.DataFrame] = []
    universe_manifests: dict[str, object] = {}
    for universe, specification in UNIVERSES.items():
        daily = pd.read_parquet(data_paths[universe])
        panel, manifest = build_turnover_neutralization_panel(
            daily, industry_history
        )
        panel = panel[
            panel["date"].between(specification["start"], specification["end"])
        ].copy()
        if panel.empty:
            raise RuntimeError(f"No observations remain for {universe}.")
        adjusted_opens = load_adjusted_open_cache(
            arguments.hfq_cache, panel["asset"].unique().tolist()
        )
        panel, return_manifest = attach_market_calendar_returns(
            panel, daily["date"], adjusted_opens
        )
        common_coverage = float(
            panel.drop_duplicates("date")["common_sample_coverage"].mean()
        )
        diagnostics = score_exposure_diagnostics(panel)
        diagnostics.to_csv(
            output / f"{universe}_score_exposures.csv",
            index=False,
            encoding="utf-8-sig",
        )

        monthly_frames = []
        for score in SCORE_COLUMNS:
            monthly = buffered_equal_weight_returns(panel, score)
            monthly_frames.append(monthly)
            summary, yearly = _summarize(
                monthly,
                universe=universe,
                score=score,
                minimum_months=int(specification["minimum_months"]),
                positive_years_min=int(specification["positive_years_min"]),
                common_coverage=common_coverage,
            )
            summaries.append(summary)
            yearly_frames.append(yearly)

        constrained = constrained_neutral_portfolio_returns(panel)
        constrained_summary, constrained_yearly = _summarize(
            constrained,
            universe=universe,
            score="constrained_size_industry_neutral",
            minimum_months=int(specification["minimum_months"]),
            positive_years_min=int(specification["positive_years_min"]),
            common_coverage=common_coverage,
        )
        constrained_summary.update({
            "maximum_abs_size_active_exposure": float(
                constrained["size_active_exposure"].abs().max()
            ),
            "maximum_abs_industry_active_weight": float(
                constrained["max_abs_industry_active_weight"].max()
            ),
            "maximum_realized_stock_weight": float(
                constrained["maximum_weight"].max()
            ),
            "mean_active_holdings": float(constrained["active_holdings"].mean()),
        })
        summaries.append(constrained_summary)
        yearly_frames.append(constrained_yearly)
        pd.concat(monthly_frames, ignore_index=True).to_csv(
            output / f"{universe}_monthly_score_results.csv",
            index=False,
            encoding="utf-8-sig",
        )
        constrained.to_csv(
            output / f"{universe}_monthly_constrained_portfolio.csv",
            index=False,
            encoding="utf-8-sig",
        )
        universe_manifests[universe] = {
            **manifest,
            **{f"hfq_{key}": value for key, value in return_manifest.items()},
            "period_start": specification["start"],
            "period_end": specification["end"],
            "period_months": int(panel["date"].nunique()),
            "period_mean_common_sample_coverage": common_coverage,
            "input_sha256": _sha256(data_paths[universe]),
        }

    summary_frame = pd.DataFrame(summaries)
    neutral = summary_frame["score"].isin(
        ["size_neutral_score", "size_industry_neutral_score"]
    )
    summary_frame["hac_p_bonferroni_two_neutral_scores"] = np.where(
        neutral,
        np.minimum(summary_frame["hac_p_one_sided"] * 2.0, 1.0),
        np.nan,
    )
    summary_frame["passes_attribution_gate"] = (
        neutral
        & summary_frame["valid_ic_months"].ge(summary_frame["minimum_months_gate"])
        & summary_frame["mean_rank_ic"].ge(0.02)
        & summary_frame["hac_p_bonferroni_two_neutral_scores"].le(0.05)
        & summary_frame["positive_ic_years"].ge(summary_frame["positive_years_gate"])
        & summary_frame["mean_common_sample_coverage"].ge(0.95)
        & summary_frame["minimum_selected_return_coverage"].eq(1.0)
    )
    constrained_rows = summary_frame["score"].eq(
        "constrained_size_industry_neutral"
    )
    summary_frame["passes_constrained_economic_gate"] = (
        constrained_rows
        & summary_frame["mean_net_active_return"].gt(0.0)
        & summary_frame["net_information_ratio"].ge(0.30)
        & summary_frame["valid_net_months"].ge(summary_frame["minimum_months_gate"])
        & summary_frame["minimum_return_coverage"].eq(1.0)
        & summary_frame["maximum_abs_size_active_exposure"].le(0.05005)
        & summary_frame["maximum_abs_industry_active_weight"].le(0.02005)
        & summary_frame["maximum_realized_stock_weight"].le(0.02005)
    )
    primary = summary_frame[summary_frame["score"].eq("size_industry_neutral_score")]
    constrained = summary_frame[constrained_rows]
    result = {
        "material_passport": {
            "origin_skill": "experiment-agent",
            "origin_mode": "validate",
            "origin_date": "2026-07-22",
            "verification_status": "ANALYZED",
            "version_label": "turnover_neutralization_v1",
        },
        "experiment_id": "low-turnover-neutralization-robustness-v1",
        "candidate": "low_turnover_20",
        "protocol_sha256": _sha256(protocol_path),
        "industry_history_sha256": _sha256(industry_path),
        "industry_source_raw_sha256": industry_source_manifest.get("raw_sha256"),
        "hfq_cache_sha256": hfq_manifest.get("cache_sha256"),
        "universes": universe_manifests,
        "primary_factor_independence_gate": bool(
            len(primary) == 2 and primary["passes_attribution_gate"].all()
        ),
        "constrained_portfolio_economic_gate": bool(
            len(constrained) == 2
            and constrained["passes_constrained_economic_gate"].all()
        ),
        "post_hoc_robustness_test": True,
        "deployment_status_inherited": "REJECT until every deployment gate passes",
    }
    summary_frame.to_csv(
        output / "summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(yearly_frames, ignore_index=True).to_csv(
        output / "yearly_results.csv", index=False, encoding="utf-8-sig"
    )
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary_frame.to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
