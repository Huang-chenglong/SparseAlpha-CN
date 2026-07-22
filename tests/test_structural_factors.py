import numpy as np
import pandas as pd

from sparsealpha.structural_factors import CANDIDATE_COLUMNS, compute_structural_candidates


def test_structural_candidates_do_not_use_future_rows():
    dates = pd.bdate_range("2024-01-01", periods=150)
    rows = []
    for number, asset in enumerate(["000001", "000002", "000003"]):
        for index, date in enumerate(dates):
            rows.append({
                "date": date, "asset": asset,
                "open": 10.0 + number + index * 0.01,
                "float_market_cap": 1e9 * (number + 1) + index * 1e6,
                "float_shares": 1e8 * (number + 1) + index * 1e4,
                "turnover_fraction": 0.01 + number * 0.001 + index * 1e-6,
                "is_member": True, "tradestatus": 1, "is_st": 0,
            })
    original = pd.DataFrame(rows)
    changed = original.copy()
    cutoff = dates[125]
    future = changed["date"].gt(cutoff)
    changed.loc[future, ["float_market_cap", "float_shares", "turnover_fraction"]] *= 100.0
    changed.loc[future, "open"] *= 5.0
    left = compute_structural_candidates(original)
    right = compute_structural_candidates(changed)
    left = left[left["date"].eq(cutoff)].sort_values("asset")
    right = right[right["date"].eq(cutoff)].sort_values("asset")
    assert np.allclose(
        left[CANDIDATE_COLUMNS], right[CANDIDATE_COLUMNS], equal_nan=True
    )
