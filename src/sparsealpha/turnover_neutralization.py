from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from .factor_mining import _mad_winsorize
from .industry_data import align_sw_industry_history
from .structural_factors import compute_structural_candidates


SCORE_COLUMNS = ["raw_score", "size_neutral_score", "size_industry_neutral_score"]


def _zscore(values: pd.Series) -> pd.Series:
    scale = float(values.std(ddof=0))
    return (values - values.mean()) / scale if scale > 1e-12 else values * 0.0


def _residual_score(values: pd.Series, controls: list[np.ndarray]) -> pd.Series:
    design = np.column_stack([np.ones(len(values)), *controls])
    coefficients = np.linalg.lstsq(design, values.to_numpy(), rcond=None)[0]
    residual = pd.Series(values.to_numpy() - design @ coefficients, index=values.index)
    return _zscore(residual)


def neutralize_turnover_scores(
    panel: pd.DataFrame,
    *,
    source_column: str = "low_turnover_20",
) -> pd.DataFrame:
    """Create raw, size-neutral, and size-plus-industry-neutral scores."""
    required = {"date", source_column, "float_market_cap", "sw_industry_l1"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Neutralization panel is missing {sorted(missing)}")

    output: list[pd.DataFrame] = []
    for _, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.copy()
        values = cross_section[source_column].replace([np.inf, -np.inf], np.nan)
        cap = cross_section["float_market_cap"].where(
            cross_section["float_market_cap"].gt(0.0)
        )
        industry = cross_section["sw_industry_l1"].astype("string")
        valid = values.notna() & cap.notna() & industry.notna()
        cross_section = cross_section.loc[valid].copy()
        if len(cross_section) < 30:
            continue

        winsorized = _mad_winsorize(values.loc[valid])
        size_z = _zscore(np.log(cap.loc[valid]))
        size_squared = size_z.pow(2) - size_z.pow(2).mean()
        industries = pd.get_dummies(
            industry.loc[valid], drop_first=True, dtype=float
        )
        cross_section["log_float_market_cap"] = np.log(cap.loc[valid])
        cross_section["size_z"] = size_z
        cross_section["size_squared_centered"] = size_squared
        cross_section["raw_score"] = _zscore(winsorized)
        cross_section["size_neutral_score"] = _residual_score(
            winsorized, [size_z.to_numpy(), size_squared.to_numpy()]
        )
        cross_section["size_industry_neutral_score"] = _residual_score(
            winsorized,
            [
                size_z.to_numpy(),
                size_squared.to_numpy(),
                *industries.to_numpy().T,
            ],
        )
        output.append(cross_section)
    if not output:
        raise ValueError("No monthly cross-section has enough complete observations.")
    return pd.concat(output, ignore_index=True).sort_values(["date", "asset"])


def build_turnover_neutralization_panel(
    daily: pd.DataFrame,
    industry_history: pd.DataFrame,
    *,
    source_column: str = "low_turnover_20",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a common-sample monthly panel without using future outcomes."""
    candidates = compute_structural_candidates(daily)
    eligible = (
        candidates["is_member"].fillna(False).astype(bool)
        & candidates["tradestatus"].fillna(0).eq(1)
        & candidates["is_st"].fillna(1).eq(0)
    )
    eligible_rows = candidates.loc[eligible].copy()
    last_dates = eligible_rows.groupby(
        eligible_rows["date"].dt.to_period("M"), observed=True
    )["date"].max()
    month_end = eligible_rows[eligible_rows["date"].isin(last_dates.to_numpy())].copy()
    aligned, industry_manifest = align_sw_industry_history(month_end, industry_history)
    complete = (
        aligned[source_column].replace([np.inf, -np.inf], np.nan).notna()
        & aligned["float_market_cap"].gt(0.0)
        & aligned["sw_industry_l1"].notna()
    )
    counts = aligned.assign(complete=complete).groupby("date", observed=True).agg(
        eligible_assets=("asset", "size"),
        common_assets=("complete", "sum"),
    )
    counts["common_sample_coverage"] = (
        counts["common_assets"] / counts["eligible_assets"]
    )
    panel = neutralize_turnover_scores(
        aligned.loc[complete].copy(), source_column=source_column
    )
    panel = panel.merge(
        counts.reset_index(), on="date", how="left", validate="many_to_one"
    )
    manifest = {
        **industry_manifest,
        "source_factor": source_column,
        "months": int(panel["date"].nunique()),
        "common_rows": int(len(panel)),
        "mean_common_sample_coverage": float(counts["common_sample_coverage"].mean()),
        "minimum_common_sample_coverage": float(counts["common_sample_coverage"].min()),
        "sample_rule": "same factor/cap/industry-complete rows for all score variants",
        "outcome_used_for_sample_selection": False,
    }
    return panel, manifest


def score_exposure_diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    records = []
    for date, cross_section in panel.groupby("date", sort=True):
        for score in SCORE_COLUMNS:
            industry_means = cross_section.groupby(
                "sw_industry_l1", observed=True
            )[score].mean()
            records.append({
                "date": date,
                "score": score,
                "assets": len(cross_section),
                "pearson_size_exposure": cross_section[score].corr(
                    cross_section["size_z"]
                ),
                "pearson_size_squared_exposure": cross_section[score].corr(
                    cross_section["size_squared_centered"]
                ),
                "spearman_size_exposure": cross_section[score].corr(
                    cross_section["size_z"], method="spearman"
                ),
                "max_abs_industry_mean": float(industry_means.abs().max()),
            })
    return pd.DataFrame(records)


def _buffered_target_weights(
    cross_section: pd.DataFrame,
    score: str,
    previous_selected: tuple[str, ...],
    *,
    holdings: int,
    retention_percentile: float,
) -> tuple[pd.Series, tuple[str, ...]]:
    valid = cross_section[["asset", score]].dropna().copy()
    if len(valid) < holdings * 2:
        raise ValueError("The cross-section is too small for the requested portfolio.")
    valid["asset"] = valid["asset"].astype(str)
    valid = valid.sort_values("asset").set_index("asset", drop=False)
    ranks = valid[score].rank(method="first", pct=True)
    retained = [
        asset
        for asset in previous_selected
        if asset in valid.index and ranks.loc[asset] >= retention_percentile
    ]
    fill = (
        valid.loc[~valid.index.isin(retained)]
        .sort_values(score, ascending=False, kind="mergesort")
        .head(holdings - len(retained))["asset"]
        .tolist()
    )
    selected = tuple(retained + fill)
    return pd.Series(1.0 / holdings, index=selected, dtype=float), selected


def _traded_notional(previous: pd.Series, current: pd.Series) -> float:
    assets = previous.index.union(current.index)
    return float(
        current.reindex(assets, fill_value=0.0)
        .sub(previous.reindex(assets, fill_value=0.0))
        .abs()
        .sum()
    )


def buffered_equal_weight_returns(
    panel: pd.DataFrame,
    score: str,
    *,
    holdings: int = 100,
    retention_percentile: float = 0.60,
    cost_bps_one_way: float = 20.0,
) -> pd.DataFrame:
    """Evaluate one score without conditioning selection on future-return availability."""
    previous_selected: tuple[str, ...] = ()
    previous_weights = pd.Series(dtype=float)
    records = []
    for date, cross_section in panel.groupby("date", sort=True):
        cross_section = cross_section.sort_values("asset").copy()
        weights, selected = _buffered_target_weights(
            cross_section,
            score,
            previous_selected,
            holdings=holdings,
            retention_percentile=retention_percentile,
        )
        indexed = cross_section.set_index("asset")
        selected_returns = indexed["future_return_20"].reindex(weights.index)
        observed = cross_section["future_return_20"].notna()
        benchmark_return = float(
            cross_section.loc[observed, "future_return_20"].mean()
        )
        portfolio_return = (
            float(weights.mul(selected_returns).sum())
            if selected_returns.notna().all()
            else np.nan
        )
        traded = _traded_notional(previous_weights, weights)
        cost = traded * cost_bps_one_way / 10_000.0
        gross_active = portfolio_return - benchmark_return
        ic_rows = cross_section[[score, "label"]].dropna()
        records.append({
            "date": date,
            "score": score,
            "assets": len(cross_section),
            "rank_ic": ic_rows[score].corr(ic_rows["label"], method="spearman"),
            "label_coverage": float(cross_section["label"].notna().mean()),
            "return_coverage": float(observed.mean()),
            "selected_return_coverage": float(selected_returns.notna().mean()),
            "gross_active_return": gross_active,
            "traded_notional": traded,
            "cost": cost,
            "net_active_return": gross_active - cost,
            "selected_assets": "|".join(selected),
        })
        previous_selected = selected
        previous_weights = weights
    return pd.DataFrame(records)


def project_exposure_neutral_weights(
    cross_section: pd.DataFrame,
    target: pd.Series,
    *,
    max_weight: float = 0.02,
    size_tolerance: float = 0.05,
    industry_tolerance: float = 0.02,
) -> tuple[pd.Series, dict[str, float | str]]:
    """Project a target portfolio onto long-only size/industry exposure constraints."""
    ordered = cross_section.sort_values("asset").reset_index(drop=True)
    n_assets = len(ordered)
    if n_assets * max_weight < 1.0 - 1e-12:
        raise ValueError("max_weight makes full investment infeasible")
    target_vector = target.reindex(ordered["asset"], fill_value=0.0).to_numpy()
    benchmark = np.full(n_assets, 1.0 / n_assets)
    size = ordered["size_z"].to_numpy(dtype=float)
    industries = pd.get_dummies(ordered["sw_industry_l1"], dtype=float)
    industry_matrix = industries.to_numpy(dtype=float)
    benchmark_industry = industry_matrix.T @ benchmark

    weights = cp.Variable(n_assets)
    active_industry = industry_matrix.T @ weights - benchmark_industry
    constraints = [
        cp.sum(weights) == 1.0,
        weights >= 0.0,
        weights <= max_weight,
        size @ weights <= size_tolerance,
        size @ weights >= -size_tolerance,
        active_industry <= industry_tolerance,
        active_industry >= -industry_tolerance,
    ]
    problem = cp.Problem(cp.Minimize(cp.sum_squares(weights - target_vector)), constraints)
    last_error: Exception | None = None
    solver_used = "none"
    for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver, warm_start=False, verbose=False)
        except cp.error.SolverError as error:
            last_error = error
            continue
        if weights.value is not None and problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            solver_used = str(solver)
            break
    if weights.value is None:
        raise RuntimeError(f"Exposure-neutral projection failed: {last_error or problem.status}")

    solution = np.maximum(np.asarray(weights.value).reshape(-1), 0.0)
    solution /= solution.sum()
    actual_industry = industry_matrix.T @ solution - benchmark_industry
    diagnostics: dict[str, float | str] = {
        "solver_status": str(problem.status),
        "solver": solver_used,
        "size_active_exposure": float(size @ solution),
        "max_abs_industry_active_weight": float(np.abs(actual_industry).max()),
        "maximum_weight": float(solution.max()),
        "active_holdings": float((solution > 1e-6).sum()),
        "projection_distance": float(np.linalg.norm(solution - target_vector)),
    }
    if abs(float(diagnostics["size_active_exposure"])) > size_tolerance + 5e-5:
        raise RuntimeError(
            "Solved portfolio violates the size exposure constraint: "
            f"{diagnostics['size_active_exposure']} via {solver_used} ({problem.status})."
        )
    if float(diagnostics["max_abs_industry_active_weight"]) > industry_tolerance + 5e-5:
        raise RuntimeError("Solved portfolio violates an industry exposure constraint.")
    if float(diagnostics["maximum_weight"]) > max_weight + 5e-5:
        raise RuntimeError("Solved portfolio violates the maximum-weight constraint.")
    return pd.Series(solution, index=ordered["asset"], dtype=float), diagnostics


def constrained_neutral_portfolio_returns(
    panel: pd.DataFrame,
    *,
    score: str = "size_industry_neutral_score",
    holdings: int = 100,
    retention_percentile: float = 0.60,
    cost_bps_one_way: float = 20.0,
    max_weight: float = 0.02,
    size_tolerance: float = 0.05,
    industry_tolerance: float = 0.02,
) -> pd.DataFrame:
    previous_selected: tuple[str, ...] = ()
    previous_weights = pd.Series(dtype=float)
    records = []
    for date, cross_section in panel.groupby("date", sort=True):
        target, selected = _buffered_target_weights(
            cross_section,
            score,
            previous_selected,
            holdings=holdings,
            retention_percentile=retention_percentile,
        )
        weights, diagnostics = project_exposure_neutral_weights(
            cross_section,
            target,
            max_weight=max_weight,
            size_tolerance=size_tolerance,
            industry_tolerance=industry_tolerance,
        )
        indexed = cross_section.set_index("asset")
        returns = indexed["future_return_20"].reindex(weights.index)
        observed = returns.notna()
        benchmark_return = float(returns.loc[observed].mean())
        portfolio_return = (
            float(weights.mul(returns).sum()) if returns.notna().all() else np.nan
        )
        traded = _traded_notional(previous_weights, weights)
        cost = traded * cost_bps_one_way / 10_000.0
        gross_active = portfolio_return - benchmark_return
        ic_rows = cross_section[[score, "label"]].dropna()
        records.append({
            "date": date,
            "score": score,
            "assets": len(cross_section),
            "rank_ic": ic_rows[score].corr(ic_rows["label"], method="spearman"),
            "return_coverage": float(observed.mean()),
            "gross_active_return": gross_active,
            "traded_notional": traded,
            "cost": cost,
            "net_active_return": gross_active - cost,
            "target_assets": "|".join(selected),
            **diagnostics,
        })
        previous_selected = selected
        previous_weights = weights
    return pd.DataFrame(records)
