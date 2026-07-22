from __future__ import annotations

from io import BytesIO

import pandas as pd


SW_INDUSTRY_HISTORY_URL = (
    "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls"
)


def normalize_sw_industry_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize the official Shenwan stock-industry change-history workbook."""
    aliases = {
        "股票代码": "asset",
        "计入日期": "start_date",
        "行业代码": "industry_code",
        "更新日期": "update_time",
    }
    frame = raw.rename(columns=aliases).copy()
    required = {"asset", "start_date", "industry_code", "update_time"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Shenwan industry history is missing {sorted(missing)}")

    frame["asset"] = (
        frame["asset"].astype("string").str.extract(r"(\d{6})", expand=False)
    )
    frame["industry_code"] = (
        frame["industry_code"].astype("string").str.extract(r"(\d{6})", expand=False)
    )
    frame["start_date"] = pd.to_datetime(
        frame["start_date"], errors="coerce"
    ).dt.normalize()
    frame["update_time"] = pd.to_datetime(frame["update_time"], errors="coerce")
    frame = frame.dropna(subset=["asset", "start_date", "industry_code"])
    frame["industry_l1"] = frame["industry_code"].str[:2]
    frame = frame.sort_values(["asset", "start_date", "update_time"])
    frame = frame.drop_duplicates(["asset", "start_date"], keep="last")
    return frame[
        ["asset", "start_date", "industry_code", "industry_l1", "update_time"]
    ].reset_index(drop=True)


def read_sw_industry_workbook(content: bytes) -> pd.DataFrame:
    """Parse and normalize the official XLS payload without retaining hidden state."""
    raw = pd.read_excel(
        BytesIO(content),
        dtype={"股票代码": "string", "行业代码": "string"},
    )
    return normalize_sw_industry_history(raw)


def align_sw_industry_history(
    panel: pd.DataFrame,
    history: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Backward-as-of align effective Shenwan industries to formation dates."""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["asset"].astype("string").str.zfill(6)
    events = normalize_sw_industry_history(history)
    aligned_assets: list[pd.DataFrame] = []
    for asset, asset_panel in frame.groupby("asset", sort=True):
        asset_events = events[events["asset"].eq(asset)]
        ordered = asset_panel.sort_values("date")
        if asset_events.empty:
            ordered = ordered.copy()
            ordered[["industry_start_date", "sw_industry_code", "sw_industry_l1"]] = (
                pd.NA
            )
        else:
            matched = pd.merge_asof(
                ordered,
                asset_events[["start_date", "industry_code", "industry_l1"]]
                .sort_values("start_date"),
                left_on="date",
                right_on="start_date",
                direction="backward",
                allow_exact_matches=True,
            )
            ordered = matched.rename(
                columns={
                    "start_date": "industry_start_date",
                    "industry_code": "sw_industry_code",
                    "industry_l1": "sw_industry_l1",
                }
            )
        aligned_assets.append(ordered)
    output = pd.concat(aligned_assets, ignore_index=True)
    coverage = output["sw_industry_l1"].notna()
    manifest = {
        "rows": int(len(output)),
        "assets": int(output["asset"].nunique()),
        "history_rows": int(len(events)),
        "history_assets": int(events["asset"].nunique()),
        "industry_rows": int(coverage.sum()),
        "industry_row_coverage": float(coverage.mean()),
        "alignment": "backward as-of Shenwan inclusion date; exact matches allowed",
        "unknown_assets": sorted(output.loc[~coverage, "asset"].unique().tolist()),
    }
    return output.sort_values(["date", "asset"]).reset_index(drop=True), manifest
