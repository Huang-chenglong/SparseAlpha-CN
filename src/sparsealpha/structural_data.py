from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .tdx_data import read_tdx_day_file, tdx_day_path


def normalize_gbbq_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Return effective-date free-float shares from TDX share-capital events."""
    required = {"code", "datetime", "category", "songgu_qianzongguben"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"TongdaXin gbbq data is missing {sorted(missing)}")
    events = raw.loc[raw["category"].isin([5, 9])].copy()
    events["asset"] = events["code"].astype(str).str.zfill(6)
    events["event_date"] = pd.to_datetime(
        events["datetime"].astype(str), format="%Y%m%d", errors="coerce"
    )
    # GBBQ stores share-capital fields in ten-thousand shares.
    events["float_shares"] = (
        pd.to_numeric(events["songgu_qianzongguben"], errors="coerce") * 10_000.0
    )
    events = events.dropna(subset=["event_date", "float_shares"])
    events = events[events["float_shares"].gt(0.0)]
    return (
        events.sort_values(["asset", "event_date", "category"])
        .drop_duplicates(["asset", "event_date"], keep="last")
        [["asset", "event_date", "float_shares", "category"]]
        .reset_index(drop=True)
    )


def align_tdx_structure(bars: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Backward-as-of align one asset's effective share count to its daily bars."""
    ordered_bars = bars.sort_values("date").copy()
    ordered_events = events.sort_values("event_date").copy()
    aligned = pd.merge_asof(
        ordered_bars,
        ordered_events[["event_date", "float_shares"]],
        left_on="date", right_on="event_date", direction="backward",
        allow_exact_matches=True,
    )
    aligned["raw_close"] = aligned["tdx_close"].where(aligned["tdx_close"].gt(0.0))
    aligned["float_market_cap"] = aligned["raw_close"] * aligned["float_shares"]
    aligned["turnover_fraction"] = (
        aligned["tdx_volume"] / aligned["float_shares"]
    ).where(aligned["tdx_volume"].ge(0.0) & aligned["float_shares"].gt(0.0))
    return aligned[
        ["date", "asset", "event_date", "raw_close", "float_shares",
         "float_market_cap", "turnover_fraction"]
    ]


def merge_tdx_share_structure(
    prices: pd.DataFrame,
    tdx_root: str | Path,
    gbbq_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Add local TDX free-float market cap and turnover to a daily price panel."""
    from pytdx.reader import GbbqReader

    events = normalize_gbbq_events(GbbqReader().get_df(str(gbbq_path)))
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["asset"].astype(str).str.zfill(6)
    structure_frames: list[pd.DataFrame] = []
    missing_day_files: list[str] = []
    missing_event_assets: list[str] = []
    for asset in sorted(frame["asset"].unique()):
        path = tdx_day_path(tdx_root, asset)
        if not path.exists():
            missing_day_files.append(asset)
            continue
        asset_events = events[events["asset"].eq(asset)]
        if asset_events.empty:
            missing_event_assets.append(asset)
            continue
        bars = read_tdx_day_file(path, asset)[["date", "asset", "tdx_close", "tdx_volume"]]
        structure_frames.append(align_tdx_structure(bars, asset_events))
    if not structure_frames:
        raise FileNotFoundError("No TDX daily bars could be aligned with gbbq events.")
    structure = pd.concat(structure_frames, ignore_index=True)
    output = frame.merge(structure, on=["date", "asset"], how="left", validate="one_to_one")
    coverage = output["float_market_cap"].notna()
    turnover_coverage = output["turnover_fraction"].notna()
    manifest = {
        "rows": int(len(output)),
        "assets": int(output["asset"].nunique()),
        "gbbq_event_rows": int(len(events)),
        "gbbq_event_assets": int(events["asset"].nunique()),
        "missing_tdx_day_assets": missing_day_files,
        "missing_gbbq_event_assets": missing_event_assets,
        "float_market_cap_rows": int(coverage.sum()),
        "float_market_cap_row_coverage": float(coverage.mean()),
        "turnover_rows": int(turnover_coverage.sum()),
        "turnover_row_coverage": float(turnover_coverage.mean()),
        "share_alignment": "backward as-of category 5/9 effective date",
        "share_unit": "gbbq post-event free float in ten-thousand shares",
        "market_cap": "TDX unadjusted close times free-float shares",
        "turnover": "TDX daily volume divided by free-float shares",
    }
    numeric = ["float_market_cap", "turnover_fraction"]
    output[numeric] = output[numeric].replace([np.inf, -np.inf], np.nan)
    return output.sort_values(["asset", "date"]).reset_index(drop=True), manifest
