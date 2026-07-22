import numpy as np
import pandas as pd

from sparsealpha.data import generate_synthetic_prices
from sparsealpha.factor_mining import CANDIDATE_COLUMNS, benjamini_hochberg, compute_candidate_factors


def test_candidate_library_is_frozen_and_point_in_time(tmp_path):
    prices = generate_synthetic_prices(tmp_path / "prices.parquet", "2018-01-01", "2020-12-31", 20, 19)
    cutoff = pd.Timestamp("2020-06-30")
    original = compute_candidate_factors(prices)
    changed = prices.copy()
    future = changed["date"] > cutoff
    changed.loc[future, ["open", "high", "low", "close", "volume", "amount"]] *= 2.0
    recomputed = compute_candidate_factors(changed)
    left = original.loc[original["date"] <= cutoff, CANDIDATE_COLUMNS].to_numpy()
    right = recomputed.loc[recomputed["date"] <= cutoff, CANDIDATE_COLUMNS].to_numpy()
    np.testing.assert_allclose(left, right, equal_nan=True)


def test_benjamini_hochberg_is_monotone_in_p_value_order():
    p_values = pd.Series([0.04, 0.001, 0.03, np.nan], index=list("abcd"))
    adjusted = benjamini_hochberg(p_values)
    ordered = adjusted[p_values.dropna().sort_values().index]
    assert ordered.is_monotonic_increasing
    assert adjusted["b"] == 0.003
    assert np.isnan(adjusted["d"])
