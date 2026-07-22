import numpy as np
import pandas as pd

from sparsealpha.turnover_neutralization import (
    _buffered_target_weights,
    neutralize_turnover_scores,
    project_exposure_neutral_weights,
)


def _cross_section(n_assets: int = 120) -> pd.DataFrame:
    number = np.arange(n_assets)
    size = np.linspace(-2.0, 2.0, n_assets)
    industry = np.array(["10", "20", "30"])[number % 3]
    industry_effect = pd.Series(industry).map({"10": -1.0, "20": 0.5, "30": 1.5}).to_numpy()
    idiosyncratic = np.sin(number * 1.7)
    return pd.DataFrame({
        "date": pd.Timestamp("2024-12-31"),
        "asset": [f"{value:06d}" for value in number],
        "low_turnover_20": 1.2 * size + 0.8 * size**2 + industry_effect + idiosyncratic,
        "float_market_cap": np.exp(size + 22.0),
        "sw_industry_l1": industry,
        "future_return_20": idiosyncratic / 100.0,
        "label": idiosyncratic / 100.0,
    })


def test_size_and_industry_controls_are_removed_from_scores():
    result = neutralize_turnover_scores(_cross_section())
    assert abs(result["size_neutral_score"].corr(result["size_z"])) < 1e-10
    assert abs(
        result["size_neutral_score"].corr(result["size_squared_centered"])
    ) < 1e-10
    assert abs(result["size_industry_neutral_score"].corr(result["size_z"])) < 1e-10
    industry_means = result.groupby("sw_industry_l1")[
        "size_industry_neutral_score"
    ].mean()
    assert float(industry_means.abs().max()) < 1e-10


def test_portfolio_projection_respects_all_active_exposure_limits():
    cross_section = neutralize_turnover_scores(_cross_section(240))
    target_assets = cross_section.nlargest(100, "size_industry_neutral_score")["asset"]
    target = pd.Series(0.01, index=target_assets)
    weights, diagnostics = project_exposure_neutral_weights(cross_section, target)
    assert abs(weights.sum() - 1.0) < 1e-7
    assert weights.min() >= -1e-10
    assert diagnostics["maximum_weight"] <= 0.02005
    assert abs(diagnostics["size_active_exposure"]) <= 0.05005
    assert diagnostics["max_abs_industry_active_weight"] <= 0.02005


def test_buffered_selection_does_not_read_future_outcomes():
    cross_section = neutralize_turnover_scores(_cross_section(240))
    target_left, selected_left = _buffered_target_weights(
        cross_section,
        "size_industry_neutral_score",
        (),
        holdings=100,
        retention_percentile=0.60,
    )
    changed = cross_section.copy()
    changed["future_return_20"] *= -100.0
    changed["label"] *= 100.0
    target_right, selected_right = _buffered_target_weights(
        changed,
        "size_industry_neutral_score",
        (),
        holdings=100,
        retention_percentile=0.60,
    )
    assert selected_left == selected_right
    pd.testing.assert_series_equal(target_left, target_right)
