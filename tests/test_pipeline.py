from pathlib import Path

import yaml

from sparsealpha.pipeline import run_pipeline


def test_end_to_end_pipeline(tmp_path):
    root = Path(tmp_path)
    config_dir = root / "configs"
    config_dir.mkdir()
    config = {
        "seed": 11,
        "data": {
            "path": "data/demo/prices.parquet",
            "generate_if_missing": True,
            "start": "2018-01-01",
            "end": "2023-02-28",
            "n_assets": 24,
        },
        "split": {
            "train_end": "2020-12-31",
            "validation_end": "2021-12-31",
            "test_end": "2022-12-31",
        },
        "model": {"name": "ridge", "ridge_alphas": [1.0]},
        "portfolio": {
            "strategies": ["topk_equal", "scad_l1_turnover"],
            "candidate_count": 20,
            "topk_count": 10,
            "covariance_lookback": 120,
            "risk_aversion": 1.0,
            "max_weight": 0.10,
            "turnover_penalty": 0.001,
            "scad_lambda": 0.01,
            "scad_a": 3.7,
            "max_mm_iterations": 10,
            "mm_tolerance": 1e-6,
            "cost_bps_one_way": 20,
        },
        "output": {"directory": "reports"},
    }
    config_path = config_dir / "test.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    summary = run_pipeline(config_path)
    assert set(summary["strategy"]) == {
        "eligible_equal_weight",
        "topk_equal",
        "scad_l1_turnover",
    }
    assert (root / "reports" / "report.html").exists()
    assert (root / "reports" / "summary.csv").exists()
