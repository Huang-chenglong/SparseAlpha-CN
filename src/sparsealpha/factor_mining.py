from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class CandidateDefinition:
    family: str
    hypothesis: str


CANDIDATE_DEFINITIONS = {
    "rev_1": CandidateDefinition("reversal", "One-day overreaction reverses."),
    "rev_3": CandidateDefinition("reversal", "Three-day overreaction reverses."),
    "rev_5": CandidateDefinition("reversal", "One-week overreaction reverses."),
    "rev_10": CandidateDefinition("reversal", "Two-week overreaction reverses."),
    "rev_20": CandidateDefinition("reversal", "One-month overreaction reverses."),
    "mom_20_5": CandidateDefinition("momentum", "Recent return excluding the last week persists."),
    "mom_60_5": CandidateDefinition("momentum", "Quarterly trend excluding the last week persists."),
    "mom_120_20": CandidateDefinition("momentum", "Medium-term trend excluding the last month persists."),
    "mom_252_21": CandidateDefinition("momentum", "Twelve-month trend excluding the last month persists."),
    "high_60": CandidateDefinition("trend", "Prices near their quarterly high retain strength."),
    "high_120": CandidateDefinition("trend", "Prices near their half-year high retain strength."),
    "high_252": CandidateDefinition("trend", "Prices near their 52-week high retain strength."),
    "trend_eff_20": CandidateDefinition("trend", "Directional, low-noise monthly trends persist."),
    "trend_eff_60": CandidateDefinition("trend", "Directional, low-noise quarterly trends persist."),
    "low_vol_20": CandidateDefinition("low_risk", "Lower short-horizon volatility earns better risk-adjusted returns."),
    "low_vol_60": CandidateDefinition("low_risk", "Lower quarterly volatility earns better risk-adjusted returns."),
    "low_vol_120": CandidateDefinition("low_risk", "Lower half-year volatility earns better risk-adjusted returns."),
    "low_downside_vol_20": CandidateDefinition("low_risk", "Lower recent downside volatility is rewarded."),
    "low_downside_vol_60": CandidateDefinition("low_risk", "Lower quarterly downside volatility is rewarded."),
    "low_maxret_20": CandidateDefinition("lottery", "Stocks without extreme daily gains avoid the MAX-effect discount."),
    "low_maxret_60": CandidateDefinition("lottery", "Stocks without quarterly extreme gains avoid the MAX-effect discount."),
    "low_skew_60": CandidateDefinition("lottery", "Lower positive return skew avoids lottery-like overpricing."),
    "downside_tail_60": CandidateDefinition("low_risk", "A less severe recent left tail predicts resilience."),
    "low_range_20": CandidateDefinition("low_risk", "A narrower recent high-low range signals lower risk."),
    "low_range_60": CandidateDefinition("low_risk", "A narrower quarterly high-low range signals lower risk."),
    "close_location_20": CandidateDefinition("microstructure", "Repeated closes near the daily high signal buying pressure."),
    "overnight_mom_20": CandidateDefinition("return_decomposition", "Information incorporated overnight persists."),
    "overnight_mom_60": CandidateDefinition("return_decomposition", "Quarterly overnight information persists."),
    "intraday_mom_20": CandidateDefinition("return_decomposition", "Recent intraday buying pressure persists."),
    "intraday_mom_60": CandidateDefinition("return_decomposition", "Quarterly intraday buying pressure persists."),
    "amihud_20": CandidateDefinition("liquidity", "Recent illiquidity commands a return premium."),
    "amihud_60": CandidateDefinition("liquidity", "Persistent illiquidity commands a return premium."),
    "amount_surprise_5_20": CandidateDefinition("attention", "A one-week turnover-value shock carries information."),
    "amount_surprise_20_60": CandidateDefinition("attention", "A monthly turnover-value shock carries information."),
    "volume_surprise_5_20": CandidateDefinition("attention", "A one-week volume shock carries information."),
    "volume_surprise_20_60": CandidateDefinition("attention", "A monthly volume shock carries information."),
    "low_volume_vol_20": CandidateDefinition("liquidity", "Stable recent trading volume signals lower liquidity risk."),
    "low_volume_vol_60": CandidateDefinition("liquidity", "Stable quarterly trading volume signals lower liquidity risk."),
    "low_risk_composite": CandidateDefinition("composite", "Several independent low-risk proxies reinforce one another."),
    "slow_trend_composite": CandidateDefinition("composite", "Medium-term momentum, high proximity and trend efficiency agree."),
    "intraday_strength_composite": CandidateDefinition("composite", "Intraday return and close-location buying pressure agree."),
}

CANDIDATE_COLUMNS = list(CANDIDATE_DEFINITIONS)


def _rolling(frame: pd.DataFrame, column: str, window: int, method: str) -> pd.Series:
    grouped = frame.groupby("asset", sort=False)[column]
    roller = grouped.rolling(window, min_periods=max(5, window // 2))
    return getattr(roller, method)().reset_index(level=0, drop=True)


def _return_between(frame: pd.DataFrame, older: int, newer: int) -> pd.Series:
    grouped = frame.groupby("asset", sort=False)["factor_close"]
    return grouped.shift(newer) / grouped.shift(older) - 1.0


def compute_candidate_factors(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute a frozen, point-in-time price/turnover candidate library.

    Every candidate is oriented so that a larger value represents the ex-ante
    hypothesis of a larger next-month return. Future data appear only in the label.
    """
    frame = prices.sort_values(["asset", "date"]).copy()
    frame["factor_close"] = frame["close"].where(frame["close"] > 0.0)
    frame["factor_open"] = frame["open"].where(frame["open"] > 0.0)
    grouped = frame.groupby("asset", sort=False)
    frame["ret_1"] = grouped["factor_close"].pct_change(fill_method=None)

    for horizon in (1, 3, 5, 10, 20):
        frame[f"rev_{horizon}"] = -grouped["factor_close"].pct_change(horizon, fill_method=None)
    frame["mom_20_5"] = _return_between(frame, 20, 5)
    frame["mom_60_5"] = _return_between(frame, 60, 5)
    frame["mom_120_20"] = _return_between(frame, 120, 20)
    frame["mom_252_21"] = _return_between(frame, 252, 21)

    for horizon in (60, 120, 252):
        peak = _rolling(frame, "factor_close", horizon, "max")
        frame[f"high_{horizon}"] = frame["factor_close"] / peak - 1.0
    frame["abs_ret"] = frame["ret_1"].abs()
    for horizon in (20, 60):
        signed = _rolling(frame, "ret_1", horizon, "sum")
        distance = _rolling(frame, "abs_ret", horizon, "sum")
        frame[f"trend_eff_{horizon}"] = signed / distance.replace(0.0, np.nan)

    frame["negative_ret"] = frame["ret_1"].clip(upper=0.0)
    for horizon in (20, 60, 120):
        frame[f"low_vol_{horizon}"] = -_rolling(frame, "ret_1", horizon, "std")
    for horizon in (20, 60):
        frame[f"low_downside_vol_{horizon}"] = -_rolling(frame, "negative_ret", horizon, "std")
        frame[f"low_maxret_{horizon}"] = -_rolling(frame, "ret_1", horizon, "max")
    frame["low_skew_60"] = -_rolling(frame, "ret_1", 60, "skew")
    frame["downside_tail_60"] = (
        frame.groupby("asset", sort=False)["ret_1"]
        .rolling(60, min_periods=30)
        .quantile(0.05)
        .reset_index(level=0, drop=True)
    )

    frame["daily_range"] = (frame["high"] - frame["low"]) / frame["open"].replace(0.0, np.nan)
    for horizon in (20, 60):
        frame[f"low_range_{horizon}"] = -_rolling(frame, "daily_range", horizon, "mean")
    intraday_range = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    frame["close_location"] = (frame["close"] - frame["low"]) / intraday_range - 0.5
    frame["close_location_20"] = _rolling(frame, "close_location", 20, "mean")

    previous_close = grouped["factor_close"].shift(1)
    overnight_ratio = frame["factor_open"] / previous_close
    intraday_ratio = frame["factor_close"] / frame["factor_open"]
    frame["overnight_log_return"] = np.log(overnight_ratio.where(overnight_ratio > 0.0))
    frame["intraday_log_return"] = np.log(intraday_ratio.where(intraday_ratio > 0.0))
    for horizon in (20, 60):
        frame[f"overnight_mom_{horizon}"] = _rolling(frame, "overnight_log_return", horizon, "sum")
        frame[f"intraday_mom_{horizon}"] = _rolling(frame, "intraday_log_return", horizon, "sum")

    usable_amount = frame["amount"]
    if "amount_source" in frame:
        usable_amount = usable_amount.where(frame["amount_source"].eq("tdx_actual"))
    frame["amihud_daily"] = frame["ret_1"].abs() / usable_amount.clip(lower=1.0)
    for horizon in (20, 60):
        amihud = _rolling(frame, "amihud_daily", horizon, "mean")
        frame[f"amihud_{horizon}"] = np.log(amihud.where(amihud > 0.0))

    frame["log_amount"] = np.log(usable_amount.where(usable_amount > 0.0))
    frame["log_volume"] = np.log(frame["volume"].where(frame["volume"] > 0.0))
    for short, long in ((5, 20), (20, 60)):
        for source in ("amount", "volume"):
            column = f"log_{source}"
            short_mean = _rolling(frame, column, short, "mean")
            long_mean = _rolling(frame, column, long, "mean")
            frame[f"{source}_surprise_{short}_{long}"] = short_mean - long_mean
    frame["log_volume_change"] = frame.groupby("asset", sort=False)["log_volume"].diff()
    for horizon in (20, 60):
        frame[f"low_volume_vol_{horizon}"] = -_rolling(frame, "log_volume_change", horizon, "std")

    eligible = (
        frame["is_member"].fillna(False).astype(bool)
        & frame["tradestatus"].fillna(0).eq(1)
        & frame["is_st"].fillna(1).eq(0)
    )
    composite_inputs = {
        "low_risk_composite": [
            "low_vol_60", "low_downside_vol_60", "downside_tail_60", "low_range_60"
        ],
        "slow_trend_composite": ["mom_120_20", "high_252", "trend_eff_60"],
        "intraday_strength_composite": [
            "intraday_mom_20", "intraday_mom_60", "close_location_20"
        ],
    }
    for output, inputs in composite_inputs.items():
        member_inputs = frame[inputs].where(eligible)
        current_date_ranks = member_inputs.groupby(frame["date"], sort=False).rank(pct=True)
        frame[output] = current_date_ranks.mean(axis=1)

    frame["future_return_20"] = (
        grouped["factor_open"].shift(-21) / grouped["factor_open"].shift(-1) - 1.0
    )
    eligible_return = frame["future_return_20"].where(eligible)
    benchmark = eligible_return.groupby(frame["date"]).transform("mean")
    frame["label"] = frame["future_return_20"] - benchmark
    temporary = [
        "abs_ret", "negative_ret", "daily_range", "close_location",
        "overnight_log_return", "intraday_log_return", "amihud_daily",
        "log_amount", "log_volume", "log_volume_change", "factor_close", "factor_open",
    ]
    return frame.drop(columns=temporary)


def _mad_winsorize(values: pd.Series, scale: float = 3.0) -> pd.Series:
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad <= 1e-12:
        return values
    return values.clip(median - scale * 1.4826 * mad, median + scale * 1.4826 * mad)


def make_month_end_candidate_panel(daily: pd.DataFrame) -> pd.DataFrame:
    """Select point-in-time index month ends and industry-neutralize candidates."""
    eligible = (
        daily["is_member"].fillna(False).astype(bool)
        & daily["tradestatus"].fillna(0).eq(1)
        & daily["is_st"].fillna(1).eq(0)
    )
    eligible_frame = daily.loc[eligible].copy()
    last_dates = eligible_frame.groupby(eligible_frame["date"].dt.to_period("M"))["date"].max()
    panel = eligible_frame[eligible_frame["date"].isin(last_dates.to_numpy())].copy()
    panel["industry"] = panel["industry"].astype("string").fillna("UNKNOWN")

    processed: list[pd.DataFrame] = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        industries = pd.get_dummies(cross_section["industry"], drop_first=True, dtype=float)
        design = np.column_stack([np.ones(len(cross_section)), industries.to_numpy()])
        for candidate in CANDIDATE_COLUMNS:
            values = cross_section[candidate].replace([np.inf, -np.inf], np.nan)
            valid = values.notna()
            output = pd.Series(np.nan, index=cross_section.index, dtype=float)
            if valid.sum() >= max(30, design.shape[1] + 2):
                winsorized = _mad_winsorize(values[valid])
                coefficients = np.linalg.lstsq(design[valid], winsorized.to_numpy(), rcond=None)[0]
                residual = winsorized.to_numpy() - design[valid] @ coefficients
                scale = float(np.std(residual, ddof=0))
                output.loc[valid] = residual / scale if scale > 1e-12 else 0.0
            cross_section[candidate] = output
        processed.append(cross_section)
    return pd.concat(processed, ignore_index=True).sort_values(["date", "asset"])


def _hac_mean_test(values: pd.Series, max_lag: int = 3) -> tuple[float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) < 3:
        return np.nan, np.nan
    centered = clean - clean.mean()
    long_run_variance = float(centered @ centered / len(clean))
    for lag in range(1, min(max_lag, len(clean) - 1) + 1):
        covariance = float(centered[lag:] @ centered[:-lag] / len(clean))
        long_run_variance += 2.0 * (1.0 - lag / (max_lag + 1.0)) * covariance
    standard_error = np.sqrt(max(long_run_variance, 0.0) / len(clean))
    if standard_error <= 1e-15:
        return np.nan, np.nan
    statistic = float(clean.mean() / standard_error)
    return statistic, float(norm.sf(statistic))


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Return monotone Benjamini-Hochberg adjusted q-values."""
    output = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    if valid.empty:
        return output
    count = len(valid)
    adjusted = valid.to_numpy() * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0.0, 1.0)
    output.loc[valid.index] = adjusted
    return output


def _monthly_rank_ic(panel: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for date, cross_section in panel.groupby("date", sort=True):
        for candidate in CANDIDATE_COLUMNS:
            valid = cross_section[[candidate, "label"]].dropna()
            value = valid[candidate].corr(valid["label"], method="spearman") if len(valid) >= 30 else np.nan
            records.append({"date": date, "candidate": candidate, "rank_ic": value, "n_assets": len(valid)})
    return pd.DataFrame(records)


def _long_short_returns(panel: pd.DataFrame, cost_bps_one_way: float) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    cost_rate = cost_bps_one_way / 10_000.0
    for candidate in CANDIDATE_COLUMNS:
        previous = pd.Series(dtype=float)
        for date, cross_section in panel.groupby("date", sort=True):
            valid = cross_section[["asset", candidate, "future_return_20"]].dropna()
            if len(valid) < 50:
                continue
            ranks = valid[candidate].rank(method="first", pct=True)
            long_assets = valid.loc[ranks > 0.8, "asset"]
            short_assets = valid.loc[ranks <= 0.2, "asset"]
            weights = pd.concat([
                pd.Series(1.0 / len(long_assets), index=long_assets.to_numpy()),
                pd.Series(-1.0 / len(short_assets), index=short_assets.to_numpy()),
            ])
            returns = valid.set_index("asset")["future_return_20"]
            gross = float(weights.mul(returns.reindex(weights.index)).sum())
            universe = previous.index.union(weights.index)
            traded_notional = float(
                weights.reindex(universe, fill_value=0.0)
                .sub(previous.reindex(universe, fill_value=0.0)).abs().sum()
            )
            records.append({
                "date": date, "candidate": candidate, "gross_return": gross,
                "traded_notional": traded_notional, "cost": cost_rate * traded_notional,
                "net_return": gross - cost_rate * traded_notional,
            })
            previous = weights
    return pd.DataFrame(records)


def evaluate_candidates(
    panel: pd.DataFrame, *, discovery_start: str = "2020-01-01",
    discovery_end: str = "2022-12-31", validation_start: str = "2023-01-01",
    validation_end: str = "2024-12-31", cost_bps_one_way: float = 20.0,
    discovery_ic_min: float = 0.015, discovery_q_max: float = 0.10,
    validation_ic_min: float = 0.010, minimum_positive_years: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly_ic = _monthly_rank_ic(panel)
    spreads = _long_short_returns(panel, cost_bps_one_way)
    discovery_mask = monthly_ic["date"].between(discovery_start, discovery_end)
    validation_mask = monthly_ic["date"].between(validation_start, validation_end)
    rows: list[dict[str, object]] = []
    for candidate in CANDIDATE_COLUMNS:
        discovery = monthly_ic.loc[discovery_mask & monthly_ic["candidate"].eq(candidate), "rank_ic"].dropna()
        validation = monthly_ic.loc[validation_mask & monthly_ic["candidate"].eq(candidate), "rank_ic"].dropna()
        candidate_monthly = monthly_ic.loc[monthly_ic["candidate"].eq(candidate), ["date", "rank_ic"]].dropna()
        disc_t, disc_p = _hac_mean_test(discovery)
        val_t, _ = _hac_mean_test(validation)
        yearly = candidate_monthly.groupby(candidate_monthly["date"].dt.year)["rank_ic"].mean()
        candidate_spreads = spreads[spreads["candidate"].eq(candidate)]
        discovery_net = candidate_spreads.loc[candidate_spreads["date"].between(discovery_start, discovery_end), "net_return"]
        validation_net = candidate_spreads.loc[candidate_spreads["date"].between(validation_start, validation_end), "net_return"]
        definition = CANDIDATE_DEFINITIONS[candidate]
        rows.append({
            "candidate": candidate, "family": definition.family, "hypothesis": definition.hypothesis,
            "discovery_months": len(discovery), "discovery_mean_ic": discovery.mean(),
            "discovery_icir": discovery.mean() / discovery.std(ddof=1),
            "discovery_hac_t": disc_t, "discovery_p_one_sided": disc_p,
            "validation_months": len(validation), "validation_mean_ic": validation.mean(),
            "validation_icir": validation.mean() / validation.std(ddof=1), "validation_hac_t": val_t,
            "full_mean_ic": candidate_monthly["rank_ic"].mean(),
            "positive_years": int((yearly > 0.0).sum()),
            "validation_years_positive": bool((yearly.reindex([2023, 2024]) > 0.0).all()),
            "discovery_net_spread_mean": discovery_net.mean(),
            "validation_net_spread_mean": validation_net.mean(),
        })
    summary = pd.DataFrame(rows)
    summary["discovery_q_bh"] = benjamini_hochberg(summary["discovery_p_one_sided"])
    summary["passes_research_gate"] = (
        summary["discovery_months"].ge(30) & summary["validation_months"].ge(20)
        & summary["discovery_mean_ic"].ge(discovery_ic_min)
        & summary["discovery_q_bh"].le(discovery_q_max)
        & summary["validation_mean_ic"].ge(validation_ic_min)
        & summary["positive_years"].ge(minimum_positive_years)
        & summary["validation_years_positive"]
        & summary["validation_net_spread_mean"].gt(0.0)
    )
    summary = summary.sort_values(
        ["passes_research_gate", "validation_mean_ic", "discovery_mean_ic"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    yearly_ic = (
        monthly_ic.assign(year=monthly_ic["date"].dt.year)
        .groupby(["candidate", "year"])["rank_ic"]
        .agg(mean_ic="mean", std_ic="std", months="count")
        .reset_index()
    )
    return summary, yearly_ic, monthly_ic, spreads
