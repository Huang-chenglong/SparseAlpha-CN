from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_PRICE_COLUMNS = {
    "date",
    "asset",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "industry",
    "esg_score",
}


def load_prices(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = REQUIRED_PRICE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Price data is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["asset"].astype(str)
    defaults = {
        "market_cap": np.nan,
        "is_member": True,
        "tradestatus": 1,
        "is_st": 0,
    }
    for column, default in defaults.items():
        if column not in frame:
            frame[column] = default
    frame = frame.sort_values(["asset", "date"]).reset_index(drop=True)
    if frame.duplicated(["date", "asset"]).any():
        raise ValueError("Price data contains duplicate date/asset rows.")
    return frame


def generate_synthetic_prices(
    path: str | Path,
    start: str,
    end: str,
    n_assets: int,
    seed: int,
) -> pd.DataFrame:
    """Generate deterministic, market-like demo data with no investment meaning."""
    if n_assets < 20:
        raise ValueError("Synthetic demo requires at least 20 assets.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_days = len(dates)
    assets = np.array([f"DEMO{i:04d}" for i in range(n_assets)])
    industries = np.array([f"IND{i % 6}" for i in range(n_assets)])

    market = rng.normal(0.00025, 0.010, size=n_days)
    style = rng.normal(0.0, 0.006, size=(n_days, 3))
    beta = rng.uniform(0.7, 1.3, size=n_assets)
    style_loadings = rng.normal(0.0, 0.5, size=(n_assets, 3))
    idiosyncratic = rng.normal(0.0, 0.012, size=(n_days, n_assets))
    returns = market[:, None] * beta + style @ style_loadings.T * 0.25 + idiosyncratic
    returns = np.clip(returns, -0.095, 0.095)

    base_price = rng.uniform(15.0, 80.0, size=n_assets)
    close = base_price * np.exp(np.cumsum(np.log1p(returns), axis=0))
    overnight = rng.normal(0.0, 0.0025, size=(n_days, n_assets))
    open_price = np.vstack([base_price, close[:-1]]) * (1.0 + overnight)
    spread = np.abs(rng.normal(0.008, 0.003, size=(n_days, n_assets)))
    high = np.maximum(open_price, close) * (1.0 + spread)
    low = np.minimum(open_price, close) * np.maximum(1.0 - spread, 0.01)

    base_volume = rng.lognormal(15.0, 0.6, size=n_assets)
    volume_noise = rng.lognormal(0.0, 0.35, size=(n_days, n_assets))
    volume = base_volume * volume_noise * (1.0 + 8.0 * np.abs(returns))
    amount = volume * close

    esg_base = rng.uniform(2.0, 4.2, size=n_assets)
    esg_trend = rng.normal(0.03, 0.04, size=n_assets)
    years_since_start = (dates.year.to_numpy() - dates.year[0]).astype(float)
    esg = esg_base[None, :] + years_since_start[:, None] * esg_trend[None, :]
    esg += rng.normal(0.0, 0.04, size=(n_days, n_assets))
    esg = np.clip(esg, 1.0, 5.0)

    shares = rng.lognormal(20.0, 0.7, size=n_assets)
    market_cap = close * shares[None, :]

    frame = pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), n_assets),
            "asset": np.tile(assets, n_days),
            "industry": np.tile(industries, n_days),
            "open": open_price.reshape(-1),
            "high": high.reshape(-1),
            "low": low.reshape(-1),
            "close": close.reshape(-1),
            "volume": volume.reshape(-1),
            "amount": amount.reshape(-1),
            "esg_score": esg.reshape(-1),
            "market_cap": market_cap.reshape(-1),
            "is_member": True,
            "tradestatus": 1,
            "is_st": 0,
        }
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return frame.sort_values(["asset", "date"]).reset_index(drop=True)
