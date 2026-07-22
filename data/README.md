# Data policy

Generated demo data and all licensed datasets are excluded from Git.

To run with real data, place a point-in-time Parquet file under `data/` and reference it from a private YAML configuration. Do not commit raw Wind, Huazheng, Tushare, or other restricted data unless its license explicitly permits redistribution.

`sample/esg_schema.csv` documents the minimum availability-date convention for an external ESG adapter.

The neutralization study downloads two public but generated caches that remain ignored:
the official Shenwan stock-industry change-history workbook and Tencent hfq daily bars.
Each downloader writes a manifest with source, coverage, and SHA-256. Do not commit the
bulk caches; reproduce them with `scripts/fetch_sw_industry_history.py` and
`scripts/download_tencent_hfq.py`.
