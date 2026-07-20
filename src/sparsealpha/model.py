from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def rank_ic(frame: pd.DataFrame, prediction_column: str = "prediction") -> pd.Series:
    clean = frame.dropna(subset=["label", prediction_column])
    values = {
        date: part["label"].corr(part[prediction_column], method="spearman")
        for date, part in clean.groupby("date")
    }
    return pd.Series(values, dtype=float)


@dataclass
class FittedModel:
    estimator: Any
    feature_columns: list[str]
    validation_rank_ic: float
    parameters: dict[str, Any]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(frame[self.feature_columns]), dtype=float)


def _validation_score(estimator: Any, validation: pd.DataFrame, features: list[str]) -> float:
    scored = validation[["date", "asset", "label"]].copy()
    scored["prediction"] = estimator.predict(validation[features])
    values = rank_ic(scored).dropna()
    return float(values.mean()) if len(values) else float("-inf")


def fit_cross_sectional_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    model_config: dict[str, Any],
    seed: int,
) -> FittedModel:
    name = str(model_config.get("name", "ridge")).lower()
    candidates: list[tuple[Any, dict[str, Any]]] = []

    if name == "ridge":
        for alpha in model_config.get("ridge_alphas", [0.1, 1.0, 10.0]):
            candidates.append((Ridge(alpha=float(alpha)), {"alpha": float(alpha)}))
    elif name == "lightgbm":
        from lightgbm import LGBMRegressor

        for num_leaves in model_config.get("num_leaves", [15, 31]):
            parameters = {
                "n_estimators": 250,
                "learning_rate": 0.03,
                "num_leaves": int(num_leaves),
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.0,
                "random_state": seed,
                "n_jobs": -1,
                "verbosity": -1,
            }
            candidates.append((LGBMRegressor(**parameters), {"num_leaves": int(num_leaves)}))
    else:
        raise ValueError(f"Unsupported model: {name}")

    best: tuple[float, Any, dict[str, Any]] | None = None
    for estimator, parameters in candidates:
        estimator.fit(train[features], train["label"])
        score = _validation_score(estimator, validation, features)
        if best is None or score > best[0]:
            best = (score, estimator, parameters)

    if best is None:
        raise RuntimeError("No model candidate was fitted.")
    combined = pd.concat([train, validation], ignore_index=True)
    best[1].fit(combined[features], combined["label"])
    return FittedModel(
        estimator=best[1],
        feature_columns=features,
        validation_rank_ic=best[0],
        parameters={"model": name, **best[2]},
    )

