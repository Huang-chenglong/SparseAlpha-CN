from __future__ import annotations

import numpy as np
import pandas as pd


FACTOR_COLUMNS = [
    "rev_5",
    "mom_20_5",
    "mom_60_5",
    "vol_20",
    "downside_vol_20",
    "drawdown_60",
    "amihud_20",
    "volume_surprise",
    "esg_level",
    "esg_change_252",
]


def _rolling(grouped: pd.core.groupby.SeriesGroupBy, window: int, method: str) -> pd.Series:
    roller = grouped.rolling(window, min_periods=max(5, window // 2))
    result = getattr(roller, method)()
    return result.reset_index(level=0, drop=True)


def compute_daily_factors(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.sort_values(["asset", "date"]).copy()
    grouped = frame.groupby("asset", sort=False)

    frame["ret_1"] = grouped["close"].pct_change(fill_method=None)
    frame["rev_5"] = -grouped["close"].pct_change(5, fill_method=None)
    frame["mom_20_5"] = grouped["close"].shift(5) / grouped["close"].shift(20) - 1.0
    frame["mom_60_5"] = grouped["close"].shift(5) / grouped["close"].shift(60) - 1.0
    frame["vol_20"] = _rolling(frame.groupby("asset")["ret_1"], 20, "std")

    frame["negative_ret"] = frame["ret_1"].clip(upper=0.0)
    frame["downside_vol_20"] = _rolling(frame.groupby("asset")["negative_ret"], 20, "std")
    rolling_peak = frame.groupby("asset")["close"].rolling(60, min_periods=30).max()
    rolling_peak = rolling_peak.reset_index(level=0, drop=True)
    frame["drawdown_60"] = frame["close"] / rolling_peak - 1.0

    frame["illiquidity"] = frame["ret_1"].abs() / frame["amount"].clip(lower=1.0)
    frame["amihud_20"] = _rolling(frame.groupby("asset")["illiquidity"], 20, "mean")
    volume_5 = _rolling(frame.groupby("asset")["volume"], 5, "mean")
    volume_20 = _rolling(frame.groupby("asset")["volume"], 20, "mean")
    frame["volume_surprise"] = volume_5 / volume_20.replace(0.0, np.nan) - 1.0

    frame["esg_level"] = frame.groupby(["date", "industry"])["esg_score"].rank(pct=True)
    frame["esg_change_252"] = frame["esg_score"] - grouped["esg_score"].shift(252)
    frame["log_market_cap"] = np.log(frame["market_cap"].clip(lower=1.0))

    frame["future_return_20"] = (
        grouped["open"].shift(-21) / grouped["open"].shift(-1) - 1.0
    )
    frame["benchmark_future_return_20"] = frame.groupby("date")["future_return_20"].transform("mean")
    frame["label"] = frame["future_return_20"] - frame["benchmark_future_return_20"]
    return frame.drop(columns=["negative_ret", "illiquidity"])


def month_end_panel(daily: pd.DataFrame) -> pd.DataFrame:
    dates = (
        daily[["date"]]
        .assign(month=daily["date"].dt.to_period("M"))
        .groupby("month", observed=True)["date"]
        .max()
    )
    panel = daily[daily["date"].isin(dates.to_numpy())].copy()
    return neutralize_factors(panel)


def _mad_winsorize(values: pd.Series, scale: float = 3.0) -> pd.Series:
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad <= 1e-12:
        return values
    robust_sigma = 1.4826 * mad
    return values.clip(median - scale * robust_sigma, median + scale * robust_sigma)


def neutralize_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Winsorize, size/industry neutralize, and z-score each monthly cross-section."""
    output: list[pd.DataFrame] = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        industry = pd.get_dummies(cross_section["industry"], drop_first=True, dtype=float)
        size = cross_section["log_market_cap"].fillna(cross_section["log_market_cap"].median())
        size_std = float(size.std(ddof=0))
        size = (size - size.mean()) / size_std if size_std > 1e-12 else size * 0.0
        design = np.column_stack(
            [
                np.ones(len(cross_section)),
                size,
                industry.to_numpy(),
            ]
        )
        for factor in FACTOR_COLUMNS:
            values = cross_section[factor].replace([np.inf, -np.inf], np.nan)
            if values.notna().sum() == 0:
                cross_section[factor] = np.nan
                continue
            values = values.fillna(values.median())
            values = _mad_winsorize(values)
            coefficients = np.linalg.lstsq(design, values.to_numpy(), rcond=None)[0]
            residual = values.to_numpy() - design @ coefficients
            std = float(np.std(residual, ddof=0))
            cross_section[factor] = residual / std if std > 1e-12 else 0.0
        output.append(cross_section)
    return pd.concat(output, ignore_index=True).sort_values(["date", "asset"])

