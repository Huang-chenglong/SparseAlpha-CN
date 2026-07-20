from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import run_backtests
from .config import load_config, resolve_path
from .data import generate_synthetic_prices, load_prices
from .factors import FACTOR_COLUMNS, compute_daily_factors, month_end_panel
from .model import fit_cross_sectional_model, rank_ic
from .report import write_report


def run_pipeline(config_path: str | Path) -> pd.DataFrame:
    config, project_root = load_config(config_path)
    seed = int(config.get("seed", 20260720))
    data_config = config["data"]
    data_path = resolve_path(project_root, data_config["path"])
    if not data_path.exists():
        if not data_config.get("generate_if_missing", False):
            raise FileNotFoundError(data_path)
        generate_synthetic_prices(
            data_path,
            str(data_config["start"]),
            str(data_config["end"]),
            int(data_config["n_assets"]),
            seed,
        )

    prices = load_prices(data_path)
    daily = compute_daily_factors(prices)
    panel = month_end_panel(daily)
    panel = panel.dropna(subset=["label", "future_return_20", *FACTOR_COLUMNS]).copy()

    split = config["split"]
    train_end = pd.Timestamp(split["train_end"])
    validation_end = pd.Timestamp(split["validation_end"])
    test_end = pd.Timestamp(split["test_end"])
    train = panel[panel["date"] <= train_end]
    validation = panel[(panel["date"] > train_end) & (panel["date"] <= validation_end)]
    test = panel[(panel["date"] > validation_end) & (panel["date"] <= test_end)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("At least one train/validation/test split is empty.")

    fitted = fit_cross_sectional_model(train, validation, FACTOR_COLUMNS, config["model"], seed)
    predictions = test[
        ["date", "asset", "industry", "esg_score", "future_return_20", "label", *FACTOR_COLUMNS]
    ].copy()
    predictions["prediction"] = fitted.predict(test)
    test_rank_ic = rank_ic(predictions).dropna()

    returns, weights, diagnostics, summary = run_backtests(
        predictions,
        prices,
        config["portfolio"],
    )
    metadata = {
        **fitted.parameters,
        "seed": seed,
        "features": FACTOR_COLUMNS,
        "validation_mean_rank_ic": fitted.validation_rank_ic,
        "test_mean_rank_ic": float(test_rank_ic.mean()),
        "test_rank_icir": float(test_rank_ic.mean() / test_rank_ic.std(ddof=1)) if test_rank_ic.std(ddof=1) > 0 else None,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "data_path": str(data_path),
        "synthetic_data": bool(data_config.get("generate_if_missing", False) and "demo" in data_path.parts),
    }
    output_directory = resolve_path(project_root, config["output"]["directory"])
    write_report(output_directory, predictions, returns, weights, diagnostics, summary, metadata)
    print(summary.to_string(index=False))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SparseAlpha-CN research pipeline.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to a YAML configuration file.")
    arguments = parser.parse_args()
    run_pipeline(arguments.config)


if __name__ == "__main__":
    main()

