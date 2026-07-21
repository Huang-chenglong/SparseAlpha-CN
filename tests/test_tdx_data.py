import struct

import pandas as pd

from sparsealpha.tdx_data import enrich_with_tdx_turnover, read_tdx_day_file


def _write_day(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<5If2I", *record) for record in records))


def test_read_tdx_day_file_decodes_standard_record(tmp_path):
    path = tmp_path / "sh600000.day"
    _write_day(path, [(20200102, 1000, 1100, 950, 1050, 82_500.0, 7_890, 0)])

    result = read_tdx_day_file(path, "600000")

    assert result.loc[0, "date"] == pd.Timestamp("2020-01-02")
    assert result.loc[0, "tdx_close"] == 10.5
    assert result.loc[0, "tdx_amount"] == 82_500.0
    assert result.loc[0, "tdx_volume"] == 7_890


def test_tdx_enrichment_preserves_qfq_prices_and_labels_fallback(tmp_path):
    path = tmp_path / "sh" / "lday" / "sh600000.day"
    _write_day(path, [(20200102, 1000, 1100, 950, 1050, 82_500.0, 7_890, 0)])
    prices = pd.DataFrame(
        {
            "date": ["2020-01-02", "2020-01-02"],
            "asset": ["600000", "600837"],
            "open": [8.0, 9.0],
            "high": [8.5, 9.5],
            "low": [7.5, 8.5],
            "close": [8.2, 9.2],
            "volume": [100.0, 200.0],
            "amount": [820.0, 1_840.0],
        }
    )

    result, manifest = enrich_with_tdx_turnover(prices, tmp_path)
    matched = result[result["asset"] == "600000"].iloc[0]
    fallback = result[result["asset"] == "600837"].iloc[0]

    assert matched["close"] == 8.2
    assert matched["volume"] == 7_890
    assert matched["amount"] == 82_500.0
    assert matched["amount_source"] == "tdx_actual"
    assert fallback["amount"] == 1_840.0
    assert fallback["amount_source"] == "tencent_estimate"
    assert manifest["tdx_assets_missing"] == ["600837"]
    assert manifest["tdx_matched_rows"] == 1
