import pandas as pd

from sparsealpha.industry_data import align_sw_industry_history, normalize_sw_industry_history


def test_sw_industry_history_uses_only_effective_past_records():
    raw = pd.DataFrame({
        "股票代码": ["000001", "000001", "000002"],
        "计入日期": ["2020-01-01", "2025-01-01", "2020-01-01"],
        "行业代码": ["480101", "480301", "430101"],
        "更新日期": ["2020-01-02", "2025-01-02", "2020-01-02"],
    })
    history = normalize_sw_industry_history(raw)
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2024-12-31", "2025-01-01", "2024-12-31"]),
        "asset": ["000001", "000001", "000002"],
    })
    aligned, manifest = align_sw_industry_history(panel, history)
    result = aligned.set_index(["date", "asset"])
    assert result.loc[(pd.Timestamp("2024-12-31"), "000001"), "sw_industry_code"] == "480101"
    assert result.loc[(pd.Timestamp("2025-01-01"), "000001"), "sw_industry_code"] == "480301"
    assert manifest["industry_row_coverage"] == 1.0


def test_future_industry_mutation_cannot_change_earlier_alignment():
    history = pd.DataFrame({
        "asset": ["000001", "000001"],
        "start_date": pd.to_datetime(["2020-01-01", "2025-01-01"]),
        "industry_code": ["480101", "480301"],
        "industry_l1": ["48", "48"],
        "update_time": pd.to_datetime(["2020-01-02", "2025-01-02"]),
    })
    panel = pd.DataFrame({"date": [pd.Timestamp("2024-12-31")], "asset": ["000001"]})
    left, _ = align_sw_industry_history(panel, history)
    changed = history.copy()
    changed.loc[changed["start_date"].gt("2024-12-31"), "industry_code"] = "270101"
    changed.loc[changed["start_date"].gt("2024-12-31"), "industry_l1"] = "27"
    right, _ = align_sw_industry_history(panel, changed)
    assert left["sw_industry_code"].tolist() == right["sw_industry_code"].tolist()
