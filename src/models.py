"""
Model wrappers for RUL prediction.

All models expose a sklearn-compatible fit / predict interface so they
can be swapped without changing the training script.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


class RandomForestRUL:
    """Random Forest baseline for RUL regression."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRUL":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).astype(np.float32)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.feature_importances_


class XGBoostRUL:
    """XGBoost regressor for RUL prediction."""

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set=None,
        verbose: bool = False,
    ) -> "XGBoostRUL":
        self.model.fit(X, y, eval_set=eval_set, verbose=verbose)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).astype(np.float32)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.feature_importances_
