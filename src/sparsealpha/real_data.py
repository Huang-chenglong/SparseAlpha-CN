from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


PRICE_COLUMNS = ["date", "asset", "open", "high", "low", "close", "volume", "amount"]


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def _month_ends(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="ME")


def _collect_baostock_rows(result: Any) -> list[list[str]]:
    rows: list[list[str]] = []
    while result.error_code == "0" and result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock query failed: {result.error_code} {result.error_msg}")
    return rows


def download_csi300_membership(
    cache_path: str | Path,
    start: str,
    end: str,
    *,
    refresh: bool = False,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Download monthly point-in-time CSI 300 membership with resumable caching."""
    output = Path(cache_path)
    requested = _month_ends(start, end)
    cached = pd.DataFrame()
    if output.exists() and not refresh:
        cached = pd.read_csv(output, dtype={"asset": str}, parse_dates=["membership_date", "source_update_date"])
    completed = set(pd.to_datetime(cached.get("membership_date", pd.Series(dtype="datetime64[ns]")).unique()))
    missing_dates = [date for date in requested if date not in completed]
    if not missing_dates:
        return cached.sort_values(["membership_date", "asset"]).reset_index(drop=True)

    import baostock as bs

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    rows: list[dict[str, Any]] = cached.to_dict("records")
    try:
        for number, date in enumerate(missing_dates, start=1):
            result = bs.query_hs300_stocks(date=date.strftime("%Y-%m-%d"))
            values = _collect_baostock_rows(result)
            if len(values) != 300:
                raise RuntimeError(f"Expected 300 constituents for {date.date()}, received {len(values)}")
            fields = list(result.fields)
            for value in values:
                record = dict(zip(fields, value, strict=True))
                rows.append(
                    {
                        "membership_date": date,
                        "source_update_date": pd.Timestamp(record["updateDate"]),
                        "asset": str(record["code"]).split(".")[-1].zfill(6),
                        "asset_name": record["code_name"],
                    }
                )
            frame = pd.DataFrame(rows).drop_duplicates(["membership_date", "asset"], keep="last")
            _atomic_csv(frame.sort_values(["membership_date", "asset"]), output)
            progress(f"membership {number}/{len(missing_dates)}: {date.date()}")
    finally:
        bs.logout()
    return pd.DataFrame(rows).sort_values(["membership_date", "asset"]).reset_index(drop=True)


def download_csi500_membership(
    cache_path: str | Path,
    start: str,
    end: str,
    *,
    refresh: bool = False,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Download monthly point-in-time CSI 500 membership with resumable caching."""
    output = Path(cache_path)
    requested = _month_ends(start, end)
    cached = pd.DataFrame()
    if output.exists() and not refresh:
        cached = pd.read_csv(
            output,
            dtype={"asset": str},
            parse_dates=["membership_date", "source_update_date"],
        )
    completed = set(
        pd.to_datetime(cached.get("membership_date", pd.Series(dtype="datetime64[ns]")).unique())
    )
    missing_dates = [date for date in requested if date not in completed]
    if not missing_dates:
        return cached.sort_values(["membership_date", "asset"]).reset_index(drop=True)

    import baostock as bs

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    rows: list[dict[str, Any]] = cached.to_dict("records")
    try:
        for number, date in enumerate(missing_dates, start=1):
            result = bs.query_zz500_stocks(date=date.strftime("%Y-%m-%d"))
            values = _collect_baostock_rows(result)
            if not 490 <= len(values) <= 500:
                raise RuntimeError(
                    f"Expected 490-500 constituents for {date.date()}, received {len(values)}"
                )
            fields = list(result.fields)
            for value in values:
                record = dict(zip(fields, value, strict=True))
                rows.append({
                    "membership_date": date,
                    "source_update_date": pd.Timestamp(record["updateDate"]),
                    "asset": str(record["code"]).split(".")[-1].zfill(6),
                    "asset_name": record["code_name"],
                })
            frame = pd.DataFrame(rows).drop_duplicates(["membership_date", "asset"], keep="last")
            _atomic_csv(frame.sort_values(["membership_date", "asset"]), output)
            progress(f"membership {number}/{len(missing_dates)}: {date.date()}")
    finally:
        bs.logout()
    return pd.DataFrame(rows).sort_values(["membership_date", "asset"]).reset_index(drop=True)


def _market_symbol(asset: str) -> str:
    return ("sh" if str(asset).startswith(("5", "6", "9")) else "sz") + str(asset).zfill(6)


def _normalize_tencent_prices(raw: pd.DataFrame, asset: str) -> pd.DataFrame:
    expected = {"date", "open", "high", "low", "close", "amount"}
    missing = expected.difference(raw.columns)
    if missing:
        raise ValueError(f"AkShare Tencent response for {asset} is missing {sorted(missing)}")
    frame = raw[["date", "open", "high", "low", "close", "amount"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    numeric = ["open", "high", "low", "close", "amount"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["date", "open", "high", "low", "close"])
    # Tencent labels turnover volume (in lots) as `amount`; convert lots to shares.
    frame["volume"] = frame.pop("amount") * 100.0
    # Tencent does not expose traded value. This close-price approximation is used only by Amihud.
    frame["amount"] = frame["volume"] * frame["close"]
    frame["asset"] = str(asset).zfill(6)
    return frame[PRICE_COLUMNS].sort_values("date").drop_duplicates("date", keep="last")


def _fetch_tencent_adjusted(
    symbol: str,
    start: str,
    end: str,
    *,
    adjustment: str,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Fetch Tencent adjusted prices backwards in 640-row pages.

    AkShare's public wrapper queries one page per calendar year. Tencent caps each
    response at 640 trading days, so walking backwards from the requested end date
    produces the same rows with fewer requests for multi-year research panels.
    """
    import requests

    if adjustment not in {"qfq", "hfq"}:
        raise ValueError("adjustment must be 'qfq' or 'hfq'")
    start_date = pd.Timestamp(start).normalize()
    cursor = pd.Timestamp(end).normalize()
    pages: list[pd.DataFrame] = []
    while cursor >= start_date:
        params = {
            "_var": f"kline_day{adjustment}{cursor.year}",
            "param": (
                f"{symbol},day,{start_date.date().isoformat()},"
                f"{cursor.date().isoformat()},640,{adjustment}"
            ),
            "r": "0.8205512681390605",
        }
        response = requests.get(
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()
        separator = response.text.find("={")
        if separator < 0:
            raise RuntimeError(f"Tencent returned malformed JSONP for {symbol}")
        payload = json.loads(response.text[separator + 1 :])
        data = payload.get("data", {}).get(symbol, {})
        rows = data.get(f"{adjustment}day") or data.get("day") or []
        if not rows:
            break
        page = pd.DataFrame(rows).iloc[:, :6]
        page.columns = ["date", "open", "close", "high", "low", "amount"]
        page["date"] = pd.to_datetime(page["date"], errors="coerce")
        page = page.dropna(subset=["date"])
        if page.empty:
            break
        pages.append(page)
        earliest = page["date"].min().normalize()
        if earliest <= start_date:
            break
        next_cursor = earliest - pd.Timedelta(days=1)
        if next_cursor >= cursor:
            raise RuntimeError(f"Tencent pagination did not advance for {symbol}")
        cursor = next_cursor
    if not pages:
        return pd.DataFrame(columns=["date", "open", "close", "high", "low", "amount"])
    result = pd.concat(pages, ignore_index=True).drop_duplicates("date", keep="last")
    return result[result["date"].between(start_date, pd.Timestamp(end))].sort_values("date")


def _fetch_tencent_qfq(
    symbol: str,
    start: str,
    end: str,
    *,
    timeout: float = 30.0,
) -> pd.DataFrame:
    return _fetch_tencent_adjusted(
        symbol, start, end, adjustment="qfq", timeout=timeout
    )


def _fetch_tencent_hfq(
    symbol: str,
    start: str,
    end: str,
    *,
    timeout: float = 30.0,
) -> pd.DataFrame:
    return _fetch_tencent_adjusted(
        symbol, start, end, adjustment="hfq", timeout=timeout
    )


def _download_one_tencent(
    asset: str,
    start: str,
    end: str,
    cache_directory: Path,
    refresh: bool,
    adjustment: str = "qfq",
) -> tuple[str, int, str]:
    cache_path = cache_directory / f"{asset}.csv"
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, parse_dates=["date"], dtype={"asset": str})
        if not cached.empty and set(PRICE_COLUMNS).issubset(cached.columns):
            return asset, len(cached), "cached"

    raw = _fetch_tencent_adjusted(
        _market_symbol(asset), start, end, adjustment=adjustment
    )
    frame = _normalize_tencent_prices(raw, asset)
    if frame.empty:
        raise RuntimeError(f"AkShare Tencent returned no rows for {asset}")
    _atomic_csv(frame, cache_path)
    return asset, len(frame), "downloaded"


def download_tencent_prices(
    assets: list[str],
    cache_directory: str | Path,
    start: str,
    end: str,
    *,
    workers: int = 8,
    refresh: bool = False,
    adjustment: str = "qfq",
    progress: Callable[[str], None] = print,
) -> dict[str, str]:
    """Download adjusted OHLCV; failed assets are never silently retried."""
    if adjustment not in {"qfq", "hfq"}:
        raise ValueError("adjustment must be 'qfq' or 'hfq'")
    directory = Path(cache_directory)
    directory.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download_one_tencent,
                asset,
                start,
                end,
                directory,
                refresh,
                adjustment,
            ): asset
            for asset in sorted(set(assets))
        }
        for number, future in enumerate(as_completed(futures), start=1):
            asset = futures[future]
            try:
                _, rows, source = future.result()
                status[asset] = source
                progress(f"price {number}/{len(futures)}: {asset} ({source}, {rows} rows)")
            except Exception as error:  # noqa: BLE001 - retain every provider error for audit
                errors[asset] = str(error)
                progress(f"price {number}/{len(futures)}: {asset} FAILED: {error}")
    if errors:
        error_path = directory / "download_errors.json"
        error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError(f"Price download failed for {len(errors)} assets; details: {error_path}")
    return status


def _excel_date(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    converted_numeric = pd.Timestamp("1899-12-30") + pd.to_timedelta(numeric, unit="D")
    converted_text = pd.to_datetime(values.where(numeric.isna()), errors="coerce")
    return converted_numeric.where(numeric.notna(), converted_text)


def load_wind_ratings(path: str | Path) -> pd.DataFrame:
    """Load licensed Wind ESG locally; no rows from this frame should be published."""
    raw = pd.read_excel(path)
    required = {"股票代码", "评级日期", "WindESG综合得分", "Wind行业"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Wind workbook is missing columns: {sorted(missing)}")
    ratings = pd.DataFrame(
        {
            "asset": raw["股票代码"].astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(6),
            "rating_date": _excel_date(raw["评级日期"]),
            "esg_score": pd.to_numeric(raw["WindESG综合得分"], errors="coerce"),
            "industry": raw["Wind行业"].astype("string"),
            "is_st": pd.to_numeric(raw.get("是否stpt", 0), errors="coerce").fillna(0).astype(int),
        }
    )
    ratings["industry"] = ratings["industry"].fillna("UNKNOWN").replace("<NA>", "UNKNOWN")
    ratings = ratings.dropna(subset=["asset", "rating_date", "esg_score"])
    return ratings.sort_values(["asset", "rating_date"]).drop_duplicates(
        ["asset", "rating_date"], keep="last"
    )


def _merge_ratings(prices: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    merged: list[pd.DataFrame] = []
    for asset, asset_prices in prices.groupby("asset", sort=True):
        asset_ratings = ratings[ratings["asset"] == asset].drop(columns="asset")
        part = pd.merge_asof(
            asset_prices.sort_values("date"),
            asset_ratings.sort_values("rating_date"),
            left_on="date",
            right_on="rating_date",
            direction="backward",
            allow_exact_matches=True,
        )
        merged.append(part)
    return pd.concat(merged, ignore_index=True)


def build_real_panel(
    membership_path: str | Path,
    price_cache_directory: str | Path,
    wind_path: str | Path,
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    membership = pd.read_csv(
        membership_path,
        dtype={"asset": str},
        parse_dates=["membership_date", "source_update_date"],
    )
    assets = sorted(membership["asset"].astype(str).str.zfill(6).unique())
    price_frames = []
    for asset in assets:
        path = Path(price_cache_directory) / f"{asset}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        price_frames.append(pd.read_csv(path, dtype={"asset": str}, parse_dates=["date"]))
    prices = pd.concat(price_frames, ignore_index=True)
    prices["asset"] = prices["asset"].astype(str).str.zfill(6)
    prices["month"] = prices["date"].dt.to_period("M")

    membership = membership.copy()
    membership["asset"] = membership["asset"].astype(str).str.zfill(6)
    membership["month"] = membership["membership_date"].dt.to_period("M")
    member_keys = membership[["month", "asset"]].drop_duplicates().assign(is_member=True)
    prices = prices.merge(member_keys, on=["month", "asset"], how="left")
    prices["is_member"] = prices["is_member"].eq(True)

    ratings = load_wind_ratings(wind_path)
    prices = _merge_ratings(prices.drop(columns="month"), ratings)
    prices["tradestatus"] = prices[["open", "high", "low", "close"]].gt(0.0).all(axis=1).astype(int)
    prices["market_cap"] = np.nan
    prices = prices.sort_values(["asset", "date"]).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(output, index=False)

    month_end = prices[prices["is_member"]].groupby(prices["date"].dt.to_period("M"))["date"].transform("max")
    monthly = prices[prices["is_member"] & prices["date"].eq(month_end)]
    eligible = monthly[monthly["esg_score"].notna() & monthly["is_st"].eq(0)]
    manifest = {
        "rows": int(len(prices)),
        "assets": int(prices["asset"].nunique()),
        "date_min": prices["date"].min().date().isoformat(),
        "date_max": prices["date"].max().date().isoformat(),
        "membership_months": int(membership["month"].nunique()),
        "average_month_end_members_with_prices": float(monthly.groupby(monthly["date"].dt.to_period("M"))["asset"].nunique().mean()),
        "average_month_end_eligible_with_esg": float(eligible.groupby(eligible["date"].dt.to_period("M"))["asset"].nunique().mean()),
        "esg_available_rows": int(prices["esg_score"].notna().sum()),
        "price_source": "AkShare stock_zh_a_hist_tx (Tencent), qfq",
        "membership_source": "BaoStock query_hs300_stocks, monthly snapshots",
        "esg_alignment": "backward as-of actual Wind rating_date",
        "amount_definition": "Tencent volume in lots * 100 shares * qfq close; approximation used for Amihud",
        "market_cap": "unavailable; real config must disable size neutralization",
        "wind_workbook_sha256": hashlib.sha256(Path(wind_path).read_bytes()).hexdigest(),
    }
    target_manifest = Path(manifest_path) if manifest_path else output.with_suffix(".manifest.json")
    target_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return prices, manifest


def build_price_membership_panel(
    membership_path: str | Path,
    price_cache_directory: str | Path,
    output_path: str | Path,
    *,
    industry_reference_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a price-only point-in-time index panel for an out-of-sample period.

    Historical industry labels may be carried forward from a reference panel. Assets
    absent from that reference remain in the universe under an explicit UNKNOWN label.
    No ESG value or market-cap proxy is invented.
    """
    membership = pd.read_csv(
        membership_path,
        dtype={"asset": str},
        parse_dates=["membership_date", "source_update_date"],
    )
    membership["asset"] = membership["asset"].astype(str).str.zfill(6)
    assets = sorted(membership["asset"].unique())
    prices = pd.concat(
        [
            pd.read_csv(
                Path(price_cache_directory) / f"{asset}.csv",
                dtype={"asset": str},
                parse_dates=["date"],
            )
            for asset in assets
        ],
        ignore_index=True,
    )
    prices["asset"] = prices["asset"].astype(str).str.zfill(6)
    prices["month"] = prices["date"].dt.to_period("M")
    membership["month"] = membership["membership_date"].dt.to_period("M")
    member_keys = membership[["month", "asset"]].drop_duplicates().assign(is_member=True)
    prices = prices.merge(member_keys, on=["month", "asset"], how="left")
    prices["is_member"] = prices["is_member"].eq(True)

    industry_map: dict[str, str] = {}
    if industry_reference_path is not None:
        reference = pd.read_parquet(industry_reference_path, columns=["date", "asset", "industry"])
        reference["asset"] = reference["asset"].astype(str).str.zfill(6)
        latest = (
            reference.dropna(subset=["industry"])
            .sort_values(["asset", "date"])
            .drop_duplicates("asset", keep="last")
        )
        industry_map = dict(zip(latest["asset"], latest["industry"], strict=True))
    prices["industry"] = prices["asset"].map(industry_map).fillna("UNKNOWN").astype("string")
    prices["esg_score"] = np.nan
    prices["market_cap"] = np.nan
    prices["tradestatus"] = prices[["open", "high", "low", "close"]].gt(0.0).all(axis=1).astype(int)
    prices["is_st"] = 0
    prices = prices.drop(columns="month").sort_values(["asset", "date"]).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(output, index=False)
    unknown_assets = sorted(prices.loc[prices["industry"].eq("UNKNOWN"), "asset"].unique())
    membership_counts = membership.groupby("membership_date")["asset"].nunique()
    manifest = {
        "rows": int(len(prices)),
        "assets": int(prices["asset"].nunique()),
        "date_min": prices["date"].min().date().isoformat(),
        "date_max": prices["date"].max().date().isoformat(),
        "membership_months": int(membership["month"].nunique()),
        "membership_constituents_min": int(membership_counts.min()),
        "membership_constituents_max": int(membership_counts.max()),
        "membership_months_below_nominal": {
            date.date().isoformat(): int(count)
            for date, count in membership_counts[membership_counts < membership_counts.max()].items()
        },
        "unknown_industry_assets": unknown_assets,
        "industry_alignment": "last available historical label carried forward; otherwise UNKNOWN",
        "esg_score": "unavailable and left missing",
        "market_cap": "unavailable and left missing",
        "is_st": "set to zero for index constituents; no separate point-in-time status source",
        "tradestatus": "one only when all OHLC fields are positive; zero-price rows are ineligible",
    }
    return prices, manifest
