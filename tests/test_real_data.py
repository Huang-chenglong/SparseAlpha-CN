import pandas as pd

from sparsealpha.real_data import (
    _download_one_tencent,
    _normalize_tencent_prices,
    load_wind_ratings,
)


def test_tencent_prices_are_normalized_to_project_schema():
    raw = pd.DataFrame(
        {
            "date": ["2020-01-02"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.5],
            "close": [10.5],
            "amount": [1234.0],
        }
    )
    result = _normalize_tencent_prices(raw, "600000")
    assert result.loc[0, "volume"] == 123_400.0
    assert result.loc[0, "amount"] == 123_400.0 * 10.5
    assert result.loc[0, "asset"] == "600000"


def test_completed_asset_cache_is_reused_for_delisted_security(tmp_path):
    raw = pd.DataFrame(
        {
            "date": ["2020-01-02"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.5],
            "close": [10.5],
            "amount": [1234.0],
        }
    )
    cached = _normalize_tencent_prices(raw, "600000")
    cached.to_csv(tmp_path / "600000.csv", index=False)
    asset, rows, source = _download_one_tencent(
        "600000", "2019-01-01", "2025-02-28", tmp_path, refresh=False
    )
    assert (asset, rows, source) == ("600000", 1, "cached")


def test_wind_excel_dates_are_treated_as_availability_dates(tmp_path):
    workbook = tmp_path / "wind.xlsx"
    pd.DataFrame(
        {
            "股票代码": [1],
            "评级日期": [43882],
            "WindESG综合得分": [5.82],
            "Wind行业": ["银行"],
            "是否stpt": [0],
        }
    ).to_excel(workbook, index=False)
    ratings = load_wind_ratings(workbook)
    assert ratings.loc[0, "asset"] == "000001"
    assert ratings.loc[0, "rating_date"] == pd.Timestamp("2020-02-21")
    assert ratings.loc[0, "esg_score"] == 5.82
