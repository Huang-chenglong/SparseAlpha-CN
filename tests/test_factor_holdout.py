import json

import pandas as pd

from sparsealpha.real_data import (
    _fetch_tencent_hfq,
    _fetch_tencent_qfq,
    build_price_membership_panel,
)


def test_tencent_pagination_walks_back_without_duplicate_dates(monkeypatch):
    pages = {
        "2025-01-05": [
            ["2025-01-03", "10", "11", "12", "9", "100"],
            ["2025-01-04", "11", "12", "13", "10", "110"],
            ["2025-01-05", "12", "13", "14", "11", "120"],
        ],
        "2025-01-02": [
            ["2025-01-01", "8", "9", "10", "7", "80"],
            ["2025-01-02", "9", "10", "11", "8", "90"],
        ],
    }
    requested_ends = []

    class Response:
        def __init__(self, rows):
            payload = {"data": {"sz000001": {"qfqday": rows}}}
            self.text = "qfq=" + json.dumps(payload)

        @staticmethod
        def raise_for_status():
            return None

    def fake_get(_url, *, params, timeout):
        del timeout
        end = params["param"].split(",")[3]
        requested_ends.append(end)
        return Response(pages[end])

    monkeypatch.setattr("requests.get", fake_get)
    result = _fetch_tencent_qfq("sz000001", "2025-01-01", "2025-01-05")
    assert requested_ends == ["2025-01-05", "2025-01-02"]
    assert result["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"
    ]


def test_tencent_hfq_reads_the_hfq_payload(monkeypatch):
    class Response:
        text = 'hfq={"data":{"sz000001":{"hfqday":[["2025-01-02","10","11","12","9","100"]]}}}'

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr("requests.get", lambda *_args, **_kwargs: Response())
    result = _fetch_tencent_hfq("sz000001", "2025-01-02", "2025-01-02")
    assert result[["open", "close", "high", "low"]].iloc[0].tolist() == ["10", "11", "12", "9"]


def test_price_membership_panel_keeps_unknown_new_assets(tmp_path):
    membership = pd.DataFrame({
        "membership_date": ["2025-01-31", "2025-01-31"],
        "source_update_date": ["2025-01-01", "2025-01-01"],
        "asset": ["000001", "999999"],
        "asset_name": ["known", "new"],
    })
    membership_path = tmp_path / "membership.csv"
    membership.to_csv(membership_path, index=False)
    cache = tmp_path / "prices"
    cache.mkdir()
    for asset in ("000001", "999999"):
        pd.DataFrame({
            "date": ["2025-01-31"], "asset": [asset], "open": [10.0],
            "high": [11.0], "low": [9.0], "close": [10.5],
            "volume": [100.0], "amount": [1050.0],
        }).to_csv(cache / f"{asset}.csv", index=False)
    reference = pd.DataFrame({
        "date": pd.to_datetime(["2024-12-31"]), "asset": ["000001"], "industry": ["Bank"]
    })
    reference_path = tmp_path / "reference.parquet"
    reference.to_parquet(reference_path, index=False)
    panel, manifest = build_price_membership_panel(
        membership_path, cache, tmp_path / "panel.parquet",
        industry_reference_path=reference_path,
    )
    assert panel.set_index("asset").loc["000001", "industry"] == "Bank"
    assert panel.set_index("asset").loc["999999", "industry"] == "UNKNOWN"
    assert manifest["unknown_industry_assets"] == ["999999"]
