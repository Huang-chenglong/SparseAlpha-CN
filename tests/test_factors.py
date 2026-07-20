import numpy as np
import pandas as pd

from sparsealpha.data import generate_synthetic_prices
from sparsealpha.factors import compute_daily_factors


def test_future_price_change_does_not_change_past_factor(tmp_path):
    prices = generate_synthetic_prices(tmp_path / "prices.parquet", "2019-01-01", "2020-12-31", 20, 7)
    cutoff = pd.Timestamp("2020-06-30")
    original = compute_daily_factors(prices)

    changed = prices.copy()
    changed.loc[changed["date"] > cutoff, "close"] *= 3.0
    recomputed = compute_daily_factors(changed)

    columns = ["rev_5", "mom_20_5", "mom_60_5", "vol_20"]
    left = original.loc[original["date"] <= cutoff, columns].to_numpy()
    right = recomputed.loc[recomputed["date"] <= cutoff, columns].to_numpy()
    np.testing.assert_allclose(left, right, equal_nan=True)


def test_label_uses_future_but_factor_does_not(tmp_path):
    prices = generate_synthetic_prices(tmp_path / "prices.parquet", "2019-01-01", "2020-12-31", 20, 8)
    frame = compute_daily_factors(prices)
    assert frame["label"].notna().any()
    assert frame.groupby("asset").tail(21)["label"].isna().all()

