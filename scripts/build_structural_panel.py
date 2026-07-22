from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from sparsealpha.structural_data import merge_tdx_share_structure


def main() -> None:
    parser = argparse.ArgumentParser(description="Add local TDX historical share structure.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--tdx-root", required=True)
    parser.add_argument("--gbbq", required=True)
    parser.add_argument("--output", default="data/real/csi500_structural_2020_2026.parquet")
    arguments = parser.parse_args()

    input_path = Path(arguments.data)
    prices = pd.read_parquet(input_path)
    merged, manifest = merge_tdx_share_structure(prices, arguments.tdx_root, arguments.gbbq)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output, index=False)
    manifest.update({
        "input": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "gbbq_sha256": hashlib.sha256(Path(arguments.gbbq).read_bytes()).hexdigest(),
    })
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
