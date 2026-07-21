from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sparsealpha.liquid_universe import build_liquid_ex_index_membership
from sparsealpha.real_data import build_price_membership_panel, download_tencent_prices
from sparsealpha.tdx_data import enrich_with_tdx_turnover


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an untouched liquid ex-index hash bucket.")
    parser.add_argument("--tdx-root", required=True)
    parser.add_argument(
        "--index-membership", action="append", required=True,
        help="Repeat for every CSI 300/500 point-in-time membership file.",
    )
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--membership-end", default="2026-05-31")
    parser.add_argument("--price-start", default="2019-09-01")
    parser.add_argument("--price-end", default="2026-07-20")
    parser.add_argument("--cache-directory", default="data/cache/liquid_bucket_a")
    parser.add_argument("--output", default="data/real/liquid_bucket_a_tdx_2020_2026.parquet")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bucket", type=int, default=0)
    parser.add_argument("--bucket-count", type=int, default=2)
    parser.add_argument("--member-count", type=int, default=500)
    parser.add_argument(
        "--reuse-membership", action="store_true",
        help="Reuse the already-frozen monthly_membership.csv instead of rescanning TDX.",
    )
    arguments = parser.parse_args()

    cache = Path(arguments.cache_directory)
    membership_path = cache / "monthly_membership.csv"
    if arguments.reuse_membership:
        if not membership_path.exists():
            raise FileNotFoundError(membership_path)
        membership = pd.read_csv(
            membership_path, dtype={"asset": str}, parse_dates=["membership_date"]
        )
        selection_manifest = {
            "bucket": arguments.bucket,
            "bucket_count": arguments.bucket_count,
            "bucket_rule": "sha256(asset) first 8 bytes modulo bucket_count",
            "months": int(membership["membership_date"].nunique()),
            "monthly_members": arguments.member_count,
            "asset_union": int(membership["asset"].nunique()),
            "selection": "reused frozen point-in-time membership CSV",
            "excluded_universes": "same-month CSI 300 and CSI 500 constituents",
        }
    else:
        membership, selection_manifest = build_liquid_ex_index_membership(
            arguments.tdx_root, arguments.index_membership, membership_path,
            start=arguments.start, end=arguments.membership_end,
            bucket=arguments.bucket, bucket_count=arguments.bucket_count,
            member_count=arguments.member_count,
        )
    assets = sorted(membership["asset"].unique())
    status = download_tencent_prices(
        assets, cache / "tencent_qfq", arguments.price_start, arguments.price_end,
        workers=arguments.workers,
    )
    staging = Path(arguments.output).with_suffix(".tencent.parquet")
    prices, build_manifest = build_price_membership_panel(
        membership_path, cache / "tencent_qfq", staging,
    )
    enriched, tdx_manifest = enrich_with_tdx_turnover(prices, arguments.tdx_root)
    output = Path(arguments.output)
    enriched.to_parquet(output, index=False)
    staging.unlink(missing_ok=True)
    manifest = {
        "universe": f"liquid ex-CSI300/CSI500 stable-hash bucket {arguments.bucket}",
        "membership_source": "local TongdaXin actual amount, point-in-time selection",
        "price_source": "AkShare stock_zh_a_hist_tx (Tencent), qfq",
        "downloaded_assets": sum(value == "downloaded" for value in status.values()),
        "cached_assets": sum(value == "cached" for value in status.values()),
        **selection_manifest, **build_manifest, **tdx_manifest,
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
