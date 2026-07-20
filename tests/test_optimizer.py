import numpy as np

from sparsealpha.optimizer import scad_derivative, solve_portfolio


def test_scad_derivative_piecewise_definition():
    lam = 0.1
    a = 3.7
    values = np.array([0.0, 0.1, 0.2, a * lam, 0.5])
    derivative = scad_derivative(values, lam, a)
    np.testing.assert_allclose(
        derivative,
        [lam, lam, (a * lam - 0.2) / (a - 1.0), 0.0, 0.0],
        atol=1e-12,
    )


def test_optimizer_respects_long_only_full_investment_constraints():
    n_assets = 20
    covariance = np.eye(n_assets) * 0.04
    expected = np.linspace(-0.01, 0.03, n_assets)
    result = solve_portfolio(
        expected,
        covariance,
        risk_aversion=1.0,
        turnover_penalty=0.001,
        max_weight=0.10,
        scad_lambda=0.01,
    )
    assert abs(result.weights.sum() - 1.0) < 1e-7
    assert result.weights.min() >= -1e-9
    assert result.weights.max() <= 0.10 + 1e-7
    assert result.constraint_residual < 1e-7


def test_esg_constraint_is_enforced():
    n_assets = 20
    esg = np.linspace(1.0, 5.0, n_assets)
    result = solve_portfolio(
        np.linspace(0.03, -0.01, n_assets),
        np.eye(n_assets) * 0.04,
        max_weight=0.10,
        esg_scores=esg,
        minimum_esg=3.2,
    )
    assert float(result.weights @ esg) >= 3.2 - 1e-6

