import numpy as np
import pandas as pd

from sparsealpha.adjusted_returns import attach_market_calendar_returns


def test_shared_calendar_return_uses_exact_market_offsets_and_delayed_open():
    calendar = pd.bdate_range("2024-01-01", periods=30)
    panel = pd.DataFrame({
        "date": [calendar[0], calendar[0]],
        "asset": ["000001", "000002"],
        "future_return_20": [999.0, 999.0],
        "label": [999.0, 999.0],
    })
    rows = []
    for asset, multiplier in (("000001", 1.0), ("000002", 2.0)):
        for index, date in enumerate(calendar):
            if asset == "000002" and index == 1:
                continue
            rows.append({
                "date": date,
                "asset": asset,
                "open": multiplier * (100 + index),
                "close": multiplier * (100 + index + 0.5),
            })
    adjusted = pd.DataFrame(rows)
    result, manifest = attach_market_calendar_returns(panel, calendar, adjusted)
    first = result.set_index("asset").loc["000001"]
    delayed = result.set_index("asset").loc["000002"]
    assert first["return_entry_date"] == calendar[1]
    assert first["return_exit_date"] == calendar[21]
    assert np.isclose(first["future_return_20"], 121 / 101 - 1)
    assert delayed["return_entry_date"] == calendar[2]
    assert delayed["entry_delay_sessions"] == 1
    assert np.isclose(delayed["future_return_20"], 121 / 102 - 1)
    assert manifest["return_coverage"] == 1.0


def test_future_returns_do_not_change_formation_columns():
    calendar = pd.bdate_range("2024-01-01", periods=30)
    panel = pd.DataFrame({
        "date": [calendar[0]],
        "asset": ["000001"],
        "raw_score": [1.25],
        "future_return_20": [0.1],
        "label": [0.1],
    })
    adjusted = pd.DataFrame({
        "date": calendar,
        "asset": "000001",
        "open": np.linspace(100.0, 130.0, len(calendar)),
        "close": np.linspace(100.5, 130.5, len(calendar)),
    })
    result, _ = attach_market_calendar_returns(panel, calendar, adjusted)
    assert result.loc[0, "raw_score"] == 1.25


def test_unfilled_entry_is_cash_and_unfilled_exit_uses_stale_close():
    calendar = pd.bdate_range("2024-01-01", periods=35)
    panel = pd.DataFrame({
        "date": [calendar[0], calendar[0]],
        "asset": ["000001", "000002"],
        "future_return_20": [np.nan, np.nan],
        "label": [np.nan, np.nan],
    })
    rows = []
    for index, date in enumerate(calendar):
        if index == 0 or index >= 8:
            rows.append({"date": date, "asset": "000001", "open": 10.0, "close": 10.0})
        if index <= 18:
            rows.append({
                "date": date,
                "asset": "000002",
                "open": 20.0 + index,
                "close": 20.5 + index,
            })
    result, manifest = attach_market_calendar_returns(panel, calendar, pd.DataFrame(rows))
    indexed = result.set_index("asset")
    assert indexed.loc["000001", "return_status"] == "entry_unfilled_cash"
    assert indexed.loc["000001", "future_return_20"] == 0.0
    assert indexed.loc["000002", "return_status"] == "exit_stale_close_mark"
    assert np.isclose(indexed.loc["000002", "future_return_20"], 38.5 / 21.0 - 1.0)
    assert manifest["entry_unfilled_cash_rows"] == 1
    assert manifest["exit_stale_close_mark_rows"] == 1
