from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .tdx_data import read_tdx_day_file


def stable_asset_bucket(asset: str, bucket_count: int = 2) -> int:
    digest = hashlib.sha256(str(asset).zfill(6).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % bucket_count


def _is_mainland_a_share(market: str, asset: str) -> bool:
    prefixes = {
        "sh": ("600", "601", "603", "605", "688", "689"),
        "sz": ("000", "001", "002", "003", "300", "301"),
    }
    return asset.startswith(prefixes[market])


def build_liquid_ex_index_membership(
    tdx_root: str | Path,
    index_membership_paths: list[str | Path],
    output_path: str | Path,
    *,
    start: str = "2020-01-01",
    end: str = "2026-05-31",
    bucket: int = 0,
    bucket_count: int = 2,
    member_count: int = 500,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select a point-in-time liquid non-index universe from local TDX turnover."""
    if not 0 <= bucket < bucket_count:
        raise ValueError("bucket must be within [0, bucket_count).")
    root = Path(tdx_root)
    rows: list[pd.DataFrame] = []
    scanned = 0
    for market in ("sh", "sz"):
        for path in sorted((root / market / "lday").glob(f"{market}*.day")):
            asset = path.stem[2:8]
            if not _is_mainland_a_share(market, asset):
                continue
            if stable_asset_bucket(asset, bucket_count) != bucket:
                continue
            scanned += 1
            bars = read_tdx_day_file(path, asset)[["date", "asset", "tdx_amount"]]
            bars["liquidity_60"] = bars["tdx_amount"].rolling(60, min_periods=30).mean()
            bars["month"] = bars["date"].dt.to_period("M")
            monthly = bars.groupby("month", as_index=False).tail(1)
            rows.append(monthly[monthly["date"].between(start, end)])
    if not rows:
        raise FileNotFoundError(f"No eligible TongdaXin A-share files found under {root}")
    candidates = pd.concat(rows, ignore_index=True)
    common_last_date = candidates.groupby("month")["date"].transform("max")
    candidates = candidates[candidates["date"].eq(common_last_date)]
    candidates = candidates[candidates["liquidity_60"].gt(0.0)]

    excluded_frames = []
    for path in index_membership_paths:
        frame = pd.read_csv(path, dtype={"asset": str}, parse_dates=["membership_date"])
        frame["asset"] = frame["asset"].astype(str).str.zfill(6)
        frame["month"] = frame["membership_date"].dt.to_period("M")
        excluded_frames.append(frame[["month", "asset"]])
    excluded = pd.concat(excluded_frames, ignore_index=True).drop_duplicates()
    candidates = candidates.merge(
        excluded.assign(is_index_member=True), on=["month", "asset"], how="left"
    )
    candidates = candidates[candidates["is_index_member"].isna()]
    selected = (
        candidates.sort_values(["month", "liquidity_60", "asset"], ascending=[True, False, True])
        .groupby("month", as_index=False)
        .head(member_count)
        .copy()
    )
    counts = selected.groupby("month")["asset"].nunique()
    if counts.empty or counts.min() != member_count:
        raise RuntimeError(
            f"Liquid universe selection returned {counts.min() if not counts.empty else 0} "
            f"rather than {member_count} assets in at least one month."
        )
    selected["membership_date"] = selected["month"].dt.to_timestamp("M")
    selected["source_update_date"] = selected["date"]
    selected["asset_name"] = "TDX-" + selected["asset"]
    membership = selected[
        ["membership_date", "source_update_date", "asset", "asset_name", "liquidity_60"]
    ].sort_values(["membership_date", "asset"])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    membership.to_csv(output, index=False, encoding="utf-8-sig")
    manifest = {
        "bucket": bucket,
        "bucket_count": bucket_count,
        "bucket_rule": "sha256(asset) first 8 bytes modulo bucket_count",
        "tdx_assets_scanned_in_bucket": scanned,
        "months": int(membership["membership_date"].nunique()),
        "monthly_members": member_count,
        "asset_union": int(membership["asset"].nunique()),
        "selection": "top trailing-60-day mean actual amount on each common month-end",
        "excluded_universes": "same-month CSI 300 and CSI 500 constituents",
    }
    return membership.reset_index(drop=True), manifest
