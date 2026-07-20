from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class OptimizationResult:
    weights: np.ndarray
    objective: float
    iterations: int
    status: str
    constraint_residual: float


def nearest_psd(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = np.maximum(eigenvalues, floor)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


def scad_derivative(weights: np.ndarray, lam: float, a: float = 3.7) -> np.ndarray:
    if lam < 0:
        raise ValueError("SCAD lambda must be non-negative.")
    if a <= 2:
        raise ValueError("SCAD a must be greater than 2.")
    values = np.abs(np.asarray(weights, dtype=float))
    derivative = np.zeros_like(values)
    derivative[values <= lam] = lam
    middle = (values > lam) & (values <= a * lam)
    derivative[middle] = (a * lam - values[middle]) / (a - 1.0)
    return derivative


def _solve_convex_subproblem(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    previous_weights: np.ndarray,
    holding_costs: np.ndarray,
    risk_aversion: float,
    turnover_penalty: float,
    max_weight: float,
    esg_scores: np.ndarray | None,
    minimum_esg: float | None,
) -> tuple[np.ndarray, float, str]:
    n_assets = len(expected_returns)
    weights = cp.Variable(n_assets)
    objective = (
        0.5 * risk_aversion * cp.quad_form(weights, cp.psd_wrap(covariance))
        - expected_returns @ weights
        + holding_costs @ weights
        + turnover_penalty * cp.norm1(weights - previous_weights)
    )
    constraints = [cp.sum(weights) == 1.0, weights >= 0.0, weights <= max_weight]
    if esg_scores is not None and minimum_esg is not None:
        constraints.append(esg_scores @ weights >= minimum_esg)
    problem = cp.Problem(cp.Minimize(objective), constraints)

    last_error: Exception | None = None
    for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver, warm_start=True, verbose=False)
        except cp.error.SolverError as error:
            last_error = error
            continue
        if weights.value is not None and problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            solution = np.maximum(np.asarray(weights.value).reshape(-1), 0.0)
            solution /= solution.sum()
            return solution, float(problem.value), str(problem.status)
    if last_error is not None:
        raise RuntimeError(f"All CVXPY solvers failed: {last_error}") from last_error
    raise RuntimeError(f"Portfolio optimization failed with status {problem.status}")


def solve_portfolio(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    previous_weights: np.ndarray | None = None,
    *,
    risk_aversion: float = 1.0,
    turnover_penalty: float = 0.0,
    max_weight: float = 0.10,
    scad_lambda: float = 0.0,
    scad_a: float = 3.7,
    max_mm_iterations: int = 20,
    tolerance: float = 1e-6,
    esg_scores: np.ndarray | None = None,
    minimum_esg: float | None = None,
) -> OptimizationResult:
    expected_returns = np.asarray(expected_returns, dtype=float).reshape(-1)
    covariance = nearest_psd(np.asarray(covariance, dtype=float))
    n_assets = len(expected_returns)
    if covariance.shape != (n_assets, n_assets):
        raise ValueError("Covariance shape does not match expected returns.")
    if n_assets * max_weight < 1.0 - 1e-12:
        raise ValueError("max_weight makes the full-investment constraint infeasible.")

    if previous_weights is None:
        previous_weights = np.zeros(n_assets)
        current = np.full(n_assets, 1.0 / n_assets)
    else:
        previous_weights = np.asarray(previous_weights, dtype=float).reshape(-1)
        if len(previous_weights) != n_assets:
            raise ValueError("Previous weights have the wrong length.")
        previous_weights = np.maximum(previous_weights, 0.0)
        total = previous_weights.sum()
        if total > 0:
            previous_weights = previous_weights / total
            current = previous_weights.copy()
        else:
            current = np.full(n_assets, 1.0 / n_assets)

    objective = float("nan")
    status = "not_solved"
    iterations = 1 if scad_lambda <= 0 else max_mm_iterations
    for iteration in range(1, iterations + 1):
        holding_costs = (
            scad_derivative(current, scad_lambda, scad_a)
            if scad_lambda > 0
            else np.zeros(n_assets)
        )
        updated, objective, status = _solve_convex_subproblem(
            expected_returns,
            covariance,
            previous_weights,
            holding_costs,
            risk_aversion,
            turnover_penalty,
            max_weight,
            esg_scores,
            minimum_esg,
        )
        relative_change = np.linalg.norm(updated - current) / max(1.0, np.linalg.norm(current))
        current = updated
        if relative_change <= tolerance:
            iterations = iteration
            break

    residual = max(abs(current.sum() - 1.0), max(0.0, -float(current.min())))
    return OptimizationResult(current, objective, iterations, status, residual)

