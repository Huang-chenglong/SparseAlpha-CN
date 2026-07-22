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


def _factor_rank_ic(frame: pd.DataFrame) -> dict[str, float | None]:
    diagnostics: dict[str, float | None] = {}
    for factor in FACTOR_COLUMNS:
        values = frame.groupby("date").apply(
            lambda part: part["label"].corr(part[factor], method="spearman"),
            include_groups=False,
        )
        mean = float(values.dropna().mean()) if values.notna().any() else None
        diagnostics[factor] = mean
    return diagnostics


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
    panel = month_end_panel(
        daily,
        neutralize_size=bool(data_config.get("neutralize_size", True)),
        neutralize_industry=bool(data_config.get("neutralize_industry", True)),
    )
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
    minimum_validation_rank_ic = float(config["model"].get("minimum_validation_rank_ic", 0.0))
    deployment_decision = (
        "ACCEPT" if fitted.validation_rank_ic >= minimum_validation_rank_ic else "REJECT"
    )

    returns, weights, diagnostics, summary = run_backtests(
        predictions,
        prices,
        config["portfolio"],
    )
    estimator_diagnostics: dict[str, object] = {}
    if hasattr(fitted.estimator, "coef_"):
        estimator_diagnostics["feature_coefficients"] = {
            factor: float(value)
            for factor, value in zip(FACTOR_COLUMNS, fitted.estimator.coef_, strict=True)
        }
    elif hasattr(fitted.estimator, "feature_importances_"):
        estimator_diagnostics["feature_importances"] = {
            factor: float(value)
            for factor, value in zip(FACTOR_COLUMNS, fitted.estimator.feature_importances_, strict=True)
        }
    monthly_counts = panel.groupby(panel["date"].dt.to_period("M"))["asset"].nunique()
    metadata = {
        **fitted.parameters,
        **estimator_diagnostics,
        "seed": seed,
        "features": FACTOR_COLUMNS,
        "validation_mean_rank_ic": fitted.validation_rank_ic,
        "minimum_validation_rank_ic": minimum_validation_rank_ic,
        "deployment_decision": deployment_decision,
        "deployment_reason": (
            "validation RankIC passed the preconfigured threshold"
            if deployment_decision == "ACCEPT"
            else "validation RankIC failed the preconfigured threshold; backtest is diagnostic only"
        ),
        "test_mean_rank_ic": float(test_rank_ic.mean()),
        "test_rank_icir": float(test_rank_ic.mean() / test_rank_ic.std(ddof=1)) if test_rank_ic.std(ddof=1) > 0 else None,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "monthly_cross_section_min": int(monthly_counts.min()),
        "monthly_cross_section_max": int(monthly_counts.max()),
        "factor_mean_rank_ic": {
            "train": _factor_rank_ic(train),
            "validation": _factor_rank_ic(validation),
            "test": _factor_rank_ic(test),
        },
        "data_path": str(data_path),
        "synthetic_data": bool(data_config.get("generate_if_missing", False) and "demo" in data_path.parts),
        "data_source": str(data_config.get("source", "external_parquet")),
        "price_adjustment": str(data_config.get("price_adjustment", "unspecified")),
        "point_in_time_membership": bool(data_config.get("point_in_time_membership", False)),
        "esg_availability_aligned": bool(data_config.get("esg_availability_aligned", False)),
        "neutralize_size": bool(data_config.get("neutralize_size", True)),
        "neutralize_industry": bool(data_config.get("neutralize_industry", True)),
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
