from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from sparsealpha.real_data import download_tencent_prices


def _cache_sha256(directory: Path, assets: list[str]) -> str:
    digest = hashlib.sha256()
    for asset in sorted(assets):
        path = directory / f"{asset}.csv"
        digest.update(asset.encode("ascii"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Tencent hfq prices for the union of research panels."
    )
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--cache", default="data/cache/tencent_hfq")
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2026-07-20")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--refresh", action="store_true")
    arguments = parser.parse_args()

    assets: set[str] = set()
    for data_path in arguments.data:
        values = pd.read_parquet(data_path, columns=["asset"])["asset"]
        assets.update(values.astype("string").str.zfill(6).dropna().tolist())
    asset_list = sorted(assets)
    cache = Path(arguments.cache)
    existing_manifest_path = cache / "manifest.json"
    if existing_manifest_path.exists() and not arguments.refresh:
        existing = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        expected = {
            "source": "Tencent hfq daily endpoint",
            "start": arguments.start,
            "end": arguments.end,
            "assets": len(asset_list),
        }
        mismatches = {
            key: (existing.get(key), value)
            for key, value in expected.items()
            if existing.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f"Existing hfq cache manifest does not match this request: {mismatches}"
            )
    completed = 0

    def progress(message: str) -> None:
        nonlocal completed
        completed += 1
        if completed % 100 == 0 or "FAILED" in message or completed == len(asset_list):
            print(message)

    status = download_tencent_prices(
        asset_list,
        cache,
        arguments.start,
        arguments.end,
        workers=arguments.workers,
        refresh=arguments.refresh,
        adjustment="hfq",
        progress=progress,
    )
    manifest = {
        "source": "Tencent hfq daily endpoint",
        "start": arguments.start,
        "end": arguments.end,
        "assets": len(asset_list),
        "downloaded": sum(value == "downloaded" for value in status.values()),
        "cached": sum(value == "cached" for value in status.values()),
        "cache_sha256": _cache_sha256(cache, asset_list),
    }
    manifest_path = cache / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
