from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .factor_mining import _hac_mean_test, _mad_winsorize, benjamini_hochberg


@dataclass(frozen=True)
class StructuralCandidate:
    hypothesis: str


CANDIDATES = {
    "small_float_cap_1": StructuralCandidate("A smaller current free float earns a size premium."),
    "small_float_cap_20": StructuralCandidate("A smoothed smaller free float earns a size premium."),
    "low_turnover_20": StructuralCandidate("Low recent share turnover earns an illiquidity premium."),
    "low_turnover_60": StructuralCandidate("Persistent low turnover earns an illiquidity premium."),
    "low_turnover_vol_60": StructuralCandidate("Stable turnover carries lower liquidity risk."),
    "turnover_cooling_20_120": StructuralCandidate("Cooling attention reverses overpricing."),
    "low_float_share_growth_120": StructuralCandidate("Recent share supply growth predicts dilution."),
    "small_illiquid_composite": StructuralCandidate("Small size and low turnover reinforce each other."),
}
CANDIDATE_COLUMNS = list(CANDIDATES)


def _rolling(frame: pd.DataFrame, column: str, window: int, method: str) -> pd.Series:
    roller = frame.groupby("asset", sort=False)[column].rolling(
        window, min_periods=max(10, window // 2)
    )
    return getattr(roller, method)().reset_index(level=0, drop=True)


def compute_structural_candidates(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.sort_values(["asset", "date"]).copy()
    frame["factor_open"] = frame["open"].where(frame["open"].gt(0.0))
    frame["usable_cap"] = frame["float_market_cap"].where(frame["float_market_cap"].gt(0.0))
    frame["usable_turnover"] = frame["turnover_fraction"].where(
        frame["turnover_fraction"].gt(0.0)
    )
    frame["small_float_cap_1"] = -np.log(frame["usable_cap"])
    frame["small_float_cap_20"] = -np.log(_rolling(frame, "usable_cap", 20, "median"))
    turnover_20 = _rolling(frame, "usable_turnover", 20, "mean")
    turnover_60 = _rolling(frame, "usable_turnover", 60, "mean")
    turnover_120 = _rolling(frame, "usable_turnover", 120, "mean")
    frame["low_turnover_20"] = -np.log(turnover_20.where(turnover_20.gt(0.0)))
    frame["low_turnover_60"] = -np.log(turnover_60.where(turnover_60.gt(0.0)))
    frame["log_turnover"] = np.log(frame["usable_turnover"])
    frame["low_turnover_vol_60"] = -_rolling(frame, "log_turnover", 60, "std")
    frame["turnover_cooling_20_120"] = (
        np.log(turnover_120.where(turnover_120.gt(0.0)))
        - np.log(turnover_20.where(turnover_20.gt(0.0)))
    )
    previous_shares = frame.groupby("asset", sort=False)["float_shares"].shift(120)
    frame["low_float_share_growth_120"] = -(
        frame["float_shares"] / previous_shares - 1.0
    )

    eligible = (
        frame["is_member"].fillna(False).astype(bool)
        & frame["tradestatus"].fillna(0).eq(1)
        & frame["is_st"].fillna(1).eq(0)
    )
    inputs = frame[["small_float_cap_20", "low_turnover_60"]].where(eligible)
    frame["small_illiquid_composite"] = inputs.groupby(frame["date"]).rank(pct=True).mean(axis=1)

    grouped = frame.groupby("asset", sort=False)
    frame["future_return_20"] = (
        grouped["factor_open"].shift(-21) / grouped["factor_open"].shift(-1) - 1.0
    )
    eligible_return = frame["future_return_20"].where(eligible)
    frame["label"] = eligible_return - eligible_return.groupby(frame["date"]).transform("mean")
    return frame.drop(columns=["factor_open", "usable_cap", "usable_turnover", "log_turnover"])


def make_month_end_panel(daily: pd.DataFrame) -> pd.DataFrame:
    eligible = (
        daily["is_member"].fillna(False).astype(bool)
        & daily["tradestatus"].fillna(0).eq(1)
        & daily["is_st"].fillna(1).eq(0)
    )
    frame = daily.loc[eligible].copy()
    last_dates = frame.groupby(frame["date"].dt.to_period("M"))["date"].max()
    panel = frame[frame["date"].isin(last_dates.to_numpy())].copy()
    processed = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        for candidate in CANDIDATE_COLUMNS:
            values = cross_section[candidate].replace([np.inf, -np.inf], np.nan)
            valid = values.notna()
            if valid.sum() < 30:
                cross_section[candidate] = np.nan
                continue
            winsorized = _mad_winsorize(values[valid])
            scale = float(winsorized.std(ddof=0))
            normalized = pd.Series(np.nan, index=cross_section.index, dtype=float)
            normalized.loc[valid] = (
                (winsorized - winsorized.mean()) / scale if scale > 1e-12 else 0.0
            )
            cross_section[candidate] = normalized
        processed.append(cross_section)
    return pd.concat(processed, ignore_index=True).sort_values(["date", "asset"])


def buffered_long_only_returns(
    panel: pd.DataFrame,
    candidate: str,
    *,
    holdings: int = 100,
    retention_percentile: float = 0.60,
    cost_bps_one_way: float = 20.0,
) -> pd.DataFrame:
    previous = pd.Series(dtype=float)
    records = []
    for date, cross_section in panel.groupby("date", sort=True):
        valid = cross_section[["asset", candidate, "label", "future_return_20"]].dropna()
        if len(valid) < holdings * 2:
            continue
        valid = valid.set_index("asset", drop=False)
        ranks = valid[candidate].rank(method="first", pct=True)
        retained = [
            asset for asset in previous.index
            if asset in valid.index and ranks.loc[asset] >= retention_percentile
        ]
        fill = (
            valid.loc[~valid.index.isin(retained)]
            .sort_values(candidate, ascending=False)
            .head(holdings - len(retained))["asset"].tolist()
        )
        selected = retained + fill
        weights = pd.Series(1.0 / len(selected), index=selected)
        traded_assets = previous.index.union(weights.index)
        traded_notional = float(
            weights.reindex(traded_assets, fill_value=0.0)
            .sub(previous.reindex(traded_assets, fill_value=0.0)).abs().sum()
        )
        portfolio_return = float(
            weights.mul(valid["future_return_20"].reindex(weights.index)).sum()
        )
        benchmark_return = float(valid["future_return_20"].mean())
        gross_active = portfolio_return - benchmark_return
        cost = traded_notional * cost_bps_one_way / 10_000.0
        records.append({
            "date": date,
            "candidate": candidate,
            "rank_ic": valid[candidate].corr(valid["label"], method="spearman"),
            "assets": len(valid),
            "gross_active_return": gross_active,
            "traded_notional": traded_notional,
            "cost": cost,
            "net_active_return": gross_active - cost,
        })
        previous = weights
    return pd.DataFrame(records)


def evaluate_structural_candidates(
    panel: pd.DataFrame,
    *,
    discovery_start: str = "2020-01-01",
    discovery_end: str = "2022-12-31",
    validation_start: str = "2023-01-01",
    validation_end: str = "2024-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly = pd.concat(
        [buffered_long_only_returns(panel, candidate) for candidate in CANDIDATE_COLUMNS],
        ignore_index=True,
    )
    rows = []
    yearly_rows = []
    for candidate in CANDIDATE_COLUMNS:
        candidate_monthly = monthly[monthly["candidate"].eq(candidate)].copy()
        discovery = candidate_monthly[candidate_monthly["date"].between(
            discovery_start, discovery_end
        )]
        validation = candidate_monthly[candidate_monthly["date"].between(
            validation_start, validation_end
        )]
        statistic, p_value = _hac_mean_test(discovery["rank_ic"])
        yearly = candidate_monthly.assign(year=candidate_monthly["date"].dt.year).groupby("year").agg(
            mean_rank_ic=("rank_ic", "mean"),
            mean_net_active_return=("net_active_return", "mean"),
            months=("rank_ic", "count"),
        )
        for year, values in yearly.iterrows():
            yearly_rows.append({"candidate": candidate, "year": year, **values.to_dict()})
        validation_net_mean = float(validation["net_active_return"].mean())
        validation_net_std = float(validation["net_active_return"].std(ddof=1))
        validation_net_ir = (
            validation_net_mean / validation_net_std * np.sqrt(12.0)
            if validation_net_std > 0.0 else np.nan
        )
        rows.append({
            "candidate": candidate,
            "hypothesis": CANDIDATES[candidate].hypothesis,
            "discovery_months": len(discovery),
            "discovery_mean_ic": float(discovery["rank_ic"].mean()),
            "discovery_hac_t": statistic,
            "discovery_p_one_sided": p_value,
            "validation_months": len(validation),
            "validation_mean_ic": float(validation["rank_ic"].mean()),
            "validation_net_active_mean": validation_net_mean,
            "validation_net_information_ratio": validation_net_ir,
            "positive_years": int((yearly["mean_rank_ic"] > 0.0).sum()),
            "validation_years_positive": bool(
                (yearly.reindex([2023, 2024])["mean_rank_ic"] > 0.0).all()
            ),
        })
    summary = pd.DataFrame(rows)
    summary["discovery_q_bh"] = benjamini_hochberg(summary["discovery_p_one_sided"])
    summary["passes_research_gate"] = (
        summary["discovery_months"].ge(30)
        & summary["validation_months"].ge(20)
        & summary["discovery_mean_ic"].ge(0.015)
        & summary["discovery_q_bh"].le(0.10)
        & summary["validation_mean_ic"].ge(0.010)
        & summary["positive_years"].ge(4)
        & summary["validation_years_positive"]
        & summary["validation_net_active_mean"].gt(0.0)
        & summary["validation_net_information_ratio"].ge(0.30)
    )
    summary = summary.sort_values(
        ["passes_research_gate", "validation_net_information_ratio", "validation_mean_ic", "candidate"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    yearly_frame = pd.DataFrame(yearly_rows)
    return summary, yearly_frame, monthly
