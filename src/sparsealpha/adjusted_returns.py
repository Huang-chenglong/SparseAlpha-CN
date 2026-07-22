from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_adjusted_open_cache(
    cache_directory: str | Path,
    assets: list[str],
) -> pd.DataFrame:
    directory = Path(cache_directory)
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for asset in sorted(set(str(value).zfill(6) for value in assets)):
        path = directory / f"{asset}.csv"
        if not path.exists():
            missing.append(asset)
            continue
        frame = pd.read_csv(
            path,
            usecols=["date", "asset", "open", "close"],
            dtype={"asset": "string"},
            parse_dates=["date"],
        )
        frame["asset"] = frame["asset"].astype("string").str.zfill(6)
        frame[["open", "close"]] = frame[["open", "close"]].apply(
            pd.to_numeric, errors="coerce"
        )
        frames.append(frame)
    if missing:
        raise FileNotFoundError(
            f"Adjusted-price cache is missing {len(missing)} assets; first: {missing[:10]}"
        )
    if not frames:
        raise FileNotFoundError("No adjusted-price cache files were found.")
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(["date", "asset"], keep="last")
        .sort_values(["asset", "date"])
    )


def attach_market_calendar_returns(
    panel: pd.DataFrame,
    market_dates: pd.Series | pd.Index | np.ndarray,
    adjusted_opens: pd.DataFrame,
    *,
    entry_offset: int = 1,
    exit_offset: int = 21,
    maximum_execution_delay: int = 5,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Attach open-to-open returns on a shared market calendar.

    Orders use the first positive adjusted open within five market sessions of the
    intended entry/exit date. Formation scores and the common sample are already
    fixed before this function reads any future open.
    """
    if not 0 < entry_offset < exit_offset:
        raise ValueError("Require 0 < entry_offset < exit_offset.")
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["asset"].astype("string").str.zfill(6)
    calendar = pd.DatetimeIndex(pd.to_datetime(market_dates).dropna().unique()).sort_values()
    calendar_position = {date: position for position, date in enumerate(calendar)}
    prices = adjusted_opens.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices["asset"] = prices["asset"].astype("string").str.zfill(6)
    prices["open"] = pd.to_numeric(prices["open"], errors="coerce")
    if "close" not in prices:
        prices["close"] = prices["open"]
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices[prices["open"].gt(0.0) & prices["close"].gt(0.0)]
    price_index = prices.set_index(["asset", "date"])[["open", "close"]].sort_index()
    priced_assets = set(price_index.index.get_level_values("asset"))

    records: list[dict[str, object]] = []
    for asset, asset_panel in frame.groupby("asset", sort=True):
        asset_prices = (
            price_index.loc[asset]
            if asset in priced_assets
            else pd.Series(dtype=float)
        )
        for row in asset_panel[["date"]].itertuples(index=False):
            position = calendar_position.get(row.date)
            entry_date = pd.NaT
            exit_date = pd.NaT
            entry_open = np.nan
            exit_open = np.nan
            entry_delay = np.nan
            exit_delay = np.nan
            if position is not None:
                for delay in range(maximum_execution_delay + 1):
                    target = position + entry_offset + delay
                    if target < len(calendar) and calendar[target] in asset_prices.index:
                        entry_date = calendar[target]
                        entry_open = float(asset_prices.loc[entry_date, "open"])
                        entry_delay = delay
                        break
                for delay in range(maximum_execution_delay + 1):
                    target = position + exit_offset + delay
                    if target < len(calendar) and calendar[target] in asset_prices.index:
                        exit_date = calendar[target]
                        exit_open = float(asset_prices.loc[exit_date, "open"])
                        exit_delay = delay
                        break
            return_status = "observed_open_to_open"
            future_return = np.nan
            full_window_available = (
                position is not None
                and position + exit_offset + maximum_execution_delay < len(calendar)
            )
            if np.isfinite(entry_open) and np.isfinite(exit_open):
                future_return = exit_open / entry_open - 1.0
            elif full_window_available and not np.isfinite(entry_open):
                # The intended order never filled; retain the sleeve as cash.
                future_return = 0.0
                return_status = "entry_unfilled_cash"
            elif full_window_available and np.isfinite(entry_open):
                cutoff = calendar[position + exit_offset + maximum_execution_delay]
                marks = asset_prices.loc[entry_date:cutoff, "close"]
                if not marks.empty:
                    exit_date = marks.index[-1]
                    future_return = float(marks.iloc[-1]) / entry_open - 1.0
                    return_status = "exit_stale_close_mark"
                else:
                    return_status = "unresolved_after_entry"
            else:
                return_status = "calendar_truncated"
            records.append({
                "date": row.date,
                "asset": asset,
                "return_entry_date": entry_date,
                "return_exit_date": exit_date,
                "entry_delay_sessions": entry_delay,
                "exit_delay_sessions": exit_delay,
                "return_status": return_status,
                "hfq_future_return_20": future_return,
            })
    returns = pd.DataFrame(records)
    output = frame.rename(
        columns={
            "future_return_20": "legacy_qfq_future_return_20",
            "label": "legacy_qfq_label",
        }
    ).merge(returns, on=["date", "asset"], how="left", validate="one_to_one")
    output["future_return_20"] = output["hfq_future_return_20"]
    benchmark = output["future_return_20"].groupby(output["date"]).transform("mean")
    output["label"] = output["future_return_20"] - benchmark
    both = output[["legacy_qfq_future_return_20", "future_return_20"]].dropna()
    comparable_correlation = np.nan
    if (
        len(both) >= 2
        and both["legacy_qfq_future_return_20"].std(ddof=0) > 0.0
        and both["future_return_20"].std(ddof=0) > 0.0
    ):
        comparable_correlation = float(
            both["legacy_qfq_future_return_20"].corr(both["future_return_20"])
        )
    manifest = {
        "rows": int(len(output)),
        "return_rows": int(output["future_return_20"].notna().sum()),
        "return_coverage": float(output["future_return_20"].notna().mean()),
        "legacy_qfq_missing_rescued": int(
            (
                output["legacy_qfq_future_return_20"].isna()
                & output["future_return_20"].notna()
            ).sum()
        ),
        "legacy_qfq_hfq_correlation": comparable_correlation,
        "median_absolute_qfq_hfq_difference": float(
            (
                both["legacy_qfq_future_return_20"]
                - both["future_return_20"]
            ).abs().median()
        ),
        "maximum_entry_delay_sessions": float(
            output["entry_delay_sessions"].max()
        ),
        "maximum_exit_delay_sessions": float(output["exit_delay_sessions"].max()),
        "observed_open_to_open_rows": int(
            output["return_status"].eq("observed_open_to_open").sum()
        ),
        "entry_unfilled_cash_rows": int(
            output["return_status"].eq("entry_unfilled_cash").sum()
        ),
        "exit_stale_close_mark_rows": int(
            output["return_status"].eq("exit_stale_close_mark").sum()
        ),
        "unresolved_or_truncated_rows": int(
            output["return_status"].isin(
                ["unresolved_after_entry", "calendar_truncated"]
            ).sum()
        ),
        "return_definition": (
            "Tencent hfq open at next shared-market session to hfq open at "
            "21st shared-market session; after five sessions an unfilled entry "
            "stays in cash and an unfilled exit uses the last available hfq close"
        ),
    }
    return output.sort_values(["date", "asset"]), manifest
