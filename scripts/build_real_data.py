from __future__ import annotations

import argparse
import json
from pathlib import Path

from sparsealpha.real_data import (
    build_real_panel,
    download_csi300_membership,
    download_tencent_prices,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local point-in-time CSI 300 + Wind ESG data.")
    parser.add_argument("--wind-file", required=True, help="Local licensed Wind ESG .xlsx file.")
    parser.add_argument("--membership-start", default="2020-01-01")
    parser.add_argument("--membership-end", default="2024-12-31")
    parser.add_argument("--price-start", default="2019-01-01")
    parser.add_argument("--price-end", default="2025-02-28")
    parser.add_argument("--cache-directory", default="data/cache")
    parser.add_argument("--output", default="data/real/csi300_wind_2020_2024.parquet")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--refresh-membership", action="store_true")
    parser.add_argument("--refresh-prices", action="store_true")
    arguments = parser.parse_args()

    cache = Path(arguments.cache_directory)
    membership_path = cache / "csi300_monthly_membership.csv"
    membership = download_csi300_membership(
        membership_path,
        arguments.membership_start,
        arguments.membership_end,
        refresh=arguments.refresh_membership,
    )
    assets = sorted(membership["asset"].astype(str).str.zfill(6).unique())
    download_tencent_prices(
        assets,
        cache / "tencent_qfq",
        arguments.price_start,
        arguments.price_end,
        workers=arguments.workers,
        refresh=arguments.refresh_prices,
    )
    _, manifest = build_real_panel(
        membership_path,
        cache / "tencent_qfq",
        arguments.wind_file,
        arguments.output,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
