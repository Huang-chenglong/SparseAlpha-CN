from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DAY_RECORD = struct.Struct("<5If2I")


def _market_prefix(asset: str) -> str:
    return "sh" if str(asset).startswith(("5", "6", "9")) else "sz"


def tdx_day_path(root: str | Path, asset: str) -> Path:
    code = str(asset).zfill(6)
    market = _market_prefix(code)
    return Path(root) / market / "lday" / f"{market}{code}.day"


def read_tdx_day_file(path: str | Path, asset: str) -> pd.DataFrame:
    """Read a standard 32-byte TongdaXin daily bar file without adjusting prices."""
    source = Path(path)
    payload = source.read_bytes()
    if len(payload) % DAY_RECORD.size:
        raise ValueError(f"TongdaXin file size is not divisible by 32 bytes: {source}")

    records = list(DAY_RECORD.iter_unpack(payload))
    frame = pd.DataFrame(
        records,
        columns=[
            "date_integer",
            "tdx_open",
            "tdx_high",
            "tdx_low",
            "tdx_close",
            "tdx_amount",
            "tdx_volume",
            "reserved",
        ],
    )
    if frame.empty:
        return pd.DataFrame(
            columns=["date", "asset", "tdx_open", "tdx_high", "tdx_low", "tdx_close", "tdx_amount", "tdx_volume"]
        )

    frame["date"] = pd.to_datetime(
        frame.pop("date_integer").astype(str), format="%Y%m%d", errors="raise"
    )
    for column in ["tdx_open", "tdx_high", "tdx_low", "tdx_close"]:
        frame[column] = frame[column] / 100.0
    frame["asset"] = str(asset).zfill(6)
    return frame[
        ["date", "asset", "tdx_open", "tdx_high", "tdx_low", "tdx_close", "tdx_amount", "tdx_volume"]
    ]


def enrich_with_tdx_turnover(
    prices: pd.DataFrame,
    tdx_root: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replace inferred turnover fields with local TongdaXin actuals where available.

    The project's qfq OHLC columns remain unchanged. Missing or delisted securities retain
    their original turnover values but are explicitly marked as estimates.
    """
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["asset"].astype(str).str.zfill(6)
    frame = frame.drop(columns=["amount_source", "volume_source"], errors="ignore")

    tdx_frames: list[pd.DataFrame] = []
    missing_assets: list[str] = []
    for asset in sorted(frame["asset"].unique()):
        path = tdx_day_path(tdx_root, asset)
        if not path.exists():
            missing_assets.append(asset)
            continue
        tdx_frames.append(read_tdx_day_file(path, asset))

    if not tdx_frames:
        raise FileNotFoundError(f"No TongdaXin .day files matched assets under {tdx_root}")

    tdx = pd.concat(tdx_frames, ignore_index=True)
    merged = frame.merge(tdx, on=["date", "asset"], how="left", validate="one_to_one")
    matched = merged["tdx_amount"].notna() & merged["tdx_volume"].notna()
    merged["amount_source"] = np.where(matched, "tdx_actual", "tencent_estimate")
    merged["volume_source"] = np.where(matched, "tdx_actual", "tencent_inferred")
    merged.loc[matched, "amount"] = merged.loc[matched, "tdx_amount"]
    merged.loc[matched, "volume"] = merged.loc[matched, "tdx_volume"]

    matched_dates = merged.loc[matched, "date"]
    manifest = {
        "rows": int(len(merged)),
        "assets": int(merged["asset"].nunique()),
        "tdx_assets_found": int(tdx["asset"].nunique()),
        "tdx_assets_missing": missing_assets,
        "tdx_matched_rows": int(matched.sum()),
        "tdx_row_coverage": float(matched.mean()),
        "tdx_date_min": matched_dates.min().date().isoformat(),
        "tdx_date_max": matched_dates.max().date().isoformat(),
        "price_columns": "Tencent qfq OHLC retained",
        "turnover_columns": "TongdaXin actual volume/amount where matched",
        "fallback": "Original Tencent-derived volume/amount retained and source-labelled",
    }
    drop_columns = [
        "tdx_open",
        "tdx_high",
        "tdx_low",
        "tdx_close",
        "tdx_amount",
        "tdx_volume",
    ]
    return (
        merged.drop(columns=drop_columns).sort_values(["asset", "date"]).reset_index(drop=True),
        manifest,
    )
