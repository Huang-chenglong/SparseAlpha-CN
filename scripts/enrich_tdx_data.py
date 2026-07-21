from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sparsealpha.tdx_data import enrich_with_tdx_turnover


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich an existing real-data panel with local TongdaXin turnover data."
    )
    parser.add_argument("--input", default="data/real/csi300_wind_2020_2024.parquet")
    parser.add_argument("--tdx-root", required=True, help="TongdaXin vipdoc directory.")
    parser.add_argument("--output", default="data/real/csi300_wind_tdx_2020_2024.parquet")
    parser.add_argument("--manifest", default=None)
    arguments = parser.parse_args()

    prices = pd.read_parquet(arguments.input)
    enriched, manifest = enrich_with_tdx_turnover(prices, arguments.tdx_root)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(output, index=False)
    manifest_path = Path(arguments.manifest) if arguments.manifest else output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
