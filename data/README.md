# Data policy

Generated demo data and all licensed datasets are excluded from Git.

To run with real data, place a point-in-time Parquet file under `data/` and reference it from a private YAML configuration. Do not commit raw Wind, Huazheng, Tushare, or other restricted data unless its license explicitly permits redistribution.

`sample/esg_schema.csv` documents the minimum availability-date convention for an external ESG adapter.

