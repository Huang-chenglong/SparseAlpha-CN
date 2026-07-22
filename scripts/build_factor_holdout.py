from __future__ import annotations

import argparse
import json
from pathlib import Path

from sparsealpha.real_data import (
    build_price_membership_panel,
    download_csi300_membership,
    download_tencent_prices,
)
from sparsealpha.tdx_data import enrich_with_tdx_turnover


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frozen 2025-2026 factor holdout panel.")
    parser.add_argument("--tdx-root", required=True)
    parser.add_argument("--membership-start", default="2025-01-01")
    parser.add_argument("--membership-end", default="2026-05-31")
    parser.add_argument("--price-start", default="2024-12-01")
    parser.add_argument("--price-end", default="2026-07-20")
    parser.add_argument("--cache-directory", default="data/cache/factor_holdout")
    parser.add_argument("--industry-reference", default="data/real/csi300_wind_tdx_2020_2024.parquet")
    parser.add_argument("--output", default="data/real/csi300_factor_holdout_2025_2026.parquet")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    cache = Path(arguments.cache_directory)
    membership_path = cache / "csi300_monthly_membership.csv"
    membership = download_csi300_membership(
        membership_path, arguments.membership_start, arguments.membership_end
    )
    assets = sorted(membership["asset"].astype(str).str.zfill(6).unique())
    status = download_tencent_prices(
        assets, cache / "tencent_qfq", arguments.price_start, arguments.price_end,
        workers=arguments.workers,
    )
    staging = Path(arguments.output).with_suffix(".tencent.parquet")
    prices, build_manifest = build_price_membership_panel(
        membership_path, cache / "tencent_qfq", staging,
        industry_reference_path=arguments.industry_reference,
    )
    enriched, tdx_manifest = enrich_with_tdx_turnover(prices, arguments.tdx_root)
    output = Path(arguments.output)
    enriched.to_parquet(output, index=False)
    staging.unlink(missing_ok=True)
    manifest = {
        "membership_source": "BaoStock query_hs300_stocks monthly snapshots",
        "price_source": "AkShare stock_zh_a_hist_tx (Tencent), qfq",
        "downloaded_assets": sum(value == "downloaded" for value in status.values()),
        "cached_assets": sum(value == "cached" for value in status.values()),
        **build_manifest,
        **tdx_manifest,
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
