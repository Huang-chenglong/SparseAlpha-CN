import pandas as pd

from sparsealpha.structural_data import align_tdx_structure, normalize_gbbq_events


def test_gbbq_units_categories_and_backward_alignment():
    raw = pd.DataFrame({
        "code": ["1", "1", "1"],
        "datetime": [20250101, 20250103, 20250104],
        "category": [5, 9, 1],
        "songgu_qianzongguben": [100.0, 200.0, 999.0],
    })
    events = normalize_gbbq_events(raw)
    assert events["float_shares"].tolist() == [1_000_000.0, 2_000_000.0]
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
        "asset": ["000001", "000001"],
        "tdx_close": [10.0, 11.0],
        "tdx_volume": [10_000.0, 20_000.0],
    })
    aligned = align_tdx_structure(bars, events)
    assert aligned["float_shares"].tolist() == [1_000_000.0, 2_000_000.0]
    assert aligned["float_market_cap"].tolist() == [10_000_000.0, 22_000_000.0]
    assert aligned["turnover_fraction"].tolist() == [0.01, 0.01]
