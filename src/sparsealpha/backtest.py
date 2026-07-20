from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .optimizer import OptimizationResult, solve_portfolio


@dataclass
class BacktestResult:
    returns: pd.DataFrame
    weights: pd.DataFrame
    diagnostics: pd.DataFrame


def _covariance_for_assets(
    prices: pd.DataFrame,
    signal_date: pd.Timestamp,
    assets: list[str],
    lookback: int,
) -> np.ndarray:
    history = prices[(prices["date"] <= signal_date) & prices["asset"].isin(assets)]
    close = history.pivot(index="date", columns="asset", values="close").reindex(columns=assets)
    returns = close.pct_change(fill_method=None).tail(lookback).replace([np.inf, -np.inf], np.nan)
    returns = returns.fillna(0.0)
    if len(returns) < 20:
        return np.eye(len(assets)) * 0.04
    return LedoitWolf().fit(returns.to_numpy()).covariance_ * 252.0


def _drift_weights(weights: pd.Series, realized_returns: pd.Series) -> pd.Series:
    values = weights * (1.0 + realized_returns.reindex(weights.index).fillna(0.0))
    total = float(values.sum())
    return values / total if total > 0 else weights


def _portfolio_metrics(returns: pd.DataFrame, weights: pd.DataFrame) -> dict[str, float]:
    values = returns["portfolio_return"].to_numpy(dtype=float)
    benchmark = returns["benchmark_return"].to_numpy(dtype=float)
    n_periods = len(values)
    annual_return = float(np.prod(1.0 + values) ** (12.0 / n_periods) - 1.0)
    annual_volatility = float(np.std(values, ddof=1) * np.sqrt(12.0)) if n_periods > 1 else 0.0
    sharpe = annual_return / annual_volatility if annual_volatility > 0 else np.nan
    equity = np.concatenate([[1.0], np.cumprod(1.0 + values)])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    excess = values - benchmark
    tracking_error = float(np.std(excess, ddof=1) * np.sqrt(12.0)) if n_periods > 1 else 0.0
    information_ratio = float(np.mean(excess) * 12.0 / tracking_error) if tracking_error > 0 else np.nan
    active_positions = weights.groupby("date")["weight"].apply(lambda x: int((x > 1e-4).sum()))
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "information_ratio": information_ratio,
        "average_turnover": float(returns["turnover"].mean()),
        "average_active_positions": float(active_positions.mean()),
        "average_esg": float(returns["portfolio_esg"].mean()),
        "average_esg_gap": float((returns["portfolio_esg"] - returns["benchmark_esg"]).mean()),
    }


def _benchmark_metrics(returns: pd.DataFrame) -> dict[str, float]:
    values = returns["benchmark_return"].to_numpy(dtype=float)
    n_periods = len(values)
    annual_return = float(np.prod(1.0 + values) ** (12.0 / n_periods) - 1.0)
    annual_volatility = float(np.std(values, ddof=1) * np.sqrt(12.0)) if n_periods > 1 else 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + values)])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": annual_return / annual_volatility if annual_volatility > 0 else np.nan,
        "max_drawdown": float(drawdown.min()),
        "information_ratio": np.nan,
        "average_turnover": np.nan,
        "average_active_positions": np.nan,
        "average_esg": float(returns["benchmark_esg"].mean()),
        "average_esg_gap": 0.0,
    }


def run_strategy(
    strategy: str,
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[BacktestResult, dict[str, float]]:
    signal_dates = sorted(pd.to_datetime(predictions["date"].unique()))
    previous_pretrade = pd.Series(dtype=float)
    return_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []

    for signal_date in signal_dates:
        eligible = predictions[predictions["date"] == signal_date].copy()
        eligible = eligible.dropna(subset=["prediction", "future_return_20", "esg_score"])
        benchmark_return = float(eligible["future_return_20"].mean())
        benchmark_esg = float(eligible["esg_score"].mean())
        top_assets = eligible.nlargest(int(config["candidate_count"]), "prediction")["asset"].tolist()
        held_assets = previous_pretrade[previous_pretrade > 1e-8].index.tolist()
        assets = list(dict.fromkeys(top_assets + held_assets))
        cross_section = eligible.set_index("asset").reindex(assets).dropna(subset=["prediction"])
        assets = cross_section.index.tolist()

        previous = previous_pretrade.reindex(assets).fillna(0.0)
        if strategy == "topk_equal":
            selected = cross_section.nlargest(int(config["topk_count"]), "prediction").index
            new_weights = pd.Series(0.0, index=assets)
            new_weights.loc[selected] = 1.0 / len(selected)
            optimization = OptimizationResult(new_weights.to_numpy(), np.nan, 0, "closed_form", 0.0)
        else:
            covariance = _covariance_for_assets(
                prices,
                signal_date,
                assets,
                int(config["covariance_lookback"]),
            )
            turnover_penalty = float(config["turnover_penalty"]) if "l1_turnover" in strategy or strategy == "scad_esg" else 0.0
            scad_lambda = float(config["scad_lambda"]) if strategy.startswith("scad") else 0.0
            esg = cross_section["esg_score"].to_numpy(dtype=float)
            minimum_esg = benchmark_esg if strategy == "scad_esg" else None
            optimization = solve_portfolio(
                cross_section["prediction"].to_numpy(dtype=float),
                covariance,
                previous.to_numpy(dtype=float),
                risk_aversion=float(config["risk_aversion"]),
                turnover_penalty=turnover_penalty,
                max_weight=float(config["max_weight"]),
                scad_lambda=scad_lambda,
                scad_a=float(config["scad_a"]),
                max_mm_iterations=int(config["max_mm_iterations"]),
                tolerance=float(config["mm_tolerance"]),
                esg_scores=esg if minimum_esg is not None else None,
                minimum_esg=minimum_esg,
            )
            new_weights = pd.Series(optimization.weights, index=assets)

        union = previous_pretrade.index.union(new_weights.index)
        if len(previous_pretrade) == 0:
            turnover = 1.0
        else:
            turnover = 0.5 * float(
                (new_weights.reindex(union).fillna(0.0) - previous_pretrade.reindex(union).fillna(0.0)).abs().sum()
            )
        realized = cross_section["future_return_20"].reindex(new_weights.index).fillna(0.0)
        gross_return = float((new_weights * realized).sum())
        cost = turnover * float(config["cost_bps_one_way"]) / 10_000.0
        portfolio_return = gross_return - cost
        portfolio_esg = float((new_weights * cross_section["esg_score"].reindex(new_weights.index)).sum())

        return_rows.append(
            {
                "date": signal_date,
                "strategy": strategy,
                "portfolio_return": portfolio_return,
                "gross_return": gross_return,
                "benchmark_return": benchmark_return,
                "turnover": turnover,
                "cost": cost,
                "portfolio_esg": portfolio_esg,
                "benchmark_esg": benchmark_esg,
            }
        )
        for asset, weight in new_weights.items():
            weight_rows.append({"date": signal_date, "strategy": strategy, "asset": asset, "weight": weight})
        diagnostic_rows.append(
            {
                "date": signal_date,
                "strategy": strategy,
                "status": optimization.status,
                "objective": optimization.objective,
                "iterations": optimization.iterations,
                "constraint_residual": optimization.constraint_residual,
            }
        )
        previous_pretrade = _drift_weights(new_weights, realized)

    result = BacktestResult(
        returns=pd.DataFrame(return_rows),
        weights=pd.DataFrame(weight_rows),
        diagnostics=pd.DataFrame(diagnostic_rows),
    )
    return result, _portfolio_metrics(result.returns, result.weights)


def run_backtests(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    returns: list[pd.DataFrame] = []
    weights: list[pd.DataFrame] = []
    diagnostics: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for strategy in config["strategies"]:
        result, metrics = run_strategy(str(strategy), predictions, prices, config)
        returns.append(result.returns)
        weights.append(result.weights)
        diagnostics.append(result.diagnostics)
        summaries.append({"strategy": strategy, **metrics})
    summaries.insert(
        0,
        {
            "strategy": "eligible_equal_weight",
            **_benchmark_metrics(returns[0]),
        },
    )
    return (
        pd.concat(returns, ignore_index=True),
        pd.concat(weights, ignore_index=True),
        pd.concat(diagnostics, ignore_index=True),
        pd.DataFrame(summaries),
    )
