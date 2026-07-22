from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
import urllib3

from sparsealpha.industry_data import SW_INDUSTRY_HISTORY_URL, read_sw_industry_workbook


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and normalize official Shenwan stock-industry history."
    )
    parser.add_argument(
        "--output", default="data/cache/sw_industry_history.parquet"
    )
    parser.add_argument("--url", default=SW_INDUSTRY_HISTORY_URL)
    parser.add_argument(
        "--allow-insecure",
        action="store_true",
        help="Disable TLS certificate verification and record that fact in the manifest.",
    )
    arguments = parser.parse_args()

    if arguments.allow_insecure:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    response = requests.get(
        arguments.url,
        headers={"User-Agent": "Mozilla/5.0 SparseAlpha-CN research client"},
        timeout=60,
        verify=not arguments.allow_insecure,
    )
    response.raise_for_status()
    content = response.content
    history = read_sw_industry_workbook(content)

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output.with_suffix(".xls")
    manifest_path = output.with_suffix(".manifest.json")
    raw_path.write_bytes(content)
    history.to_parquet(output, index=False)
    manifest = {
        "source_url": arguments.url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "tls_certificate_verified": not arguments.allow_insecure,
        "raw_sha256": hashlib.sha256(content).hexdigest(),
        "normalized_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "rows": len(history),
        "assets": int(history["asset"].nunique()),
        "minimum_start_date": history["start_date"].min().isoformat(),
        "maximum_start_date": history["start_date"].max().isoformat(),
        "maximum_source_update_time": history["update_time"].max().isoformat(),
        "effective_date_field": "计入日期/start_date",
        "classification_level": "first two digits of Shenwan industry code",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
