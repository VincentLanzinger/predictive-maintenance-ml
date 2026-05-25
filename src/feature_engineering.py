"""
Feature engineering for RUL prediction on C-MAPSS data.

Steps:
  1. Drop near-zero-variance sensors (uninformative across engines).
  2. Compute rolling-window statistics per engine per sensor.
  3. Compute and clip RUL labels on training data.
  4. Extract the last window of each test engine for inference.
  5. Standardise features (fit on training data only).
"""
from __future__ import annotations
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


_SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
_SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]


def _drop_low_variance(df: pd.DataFrame, threshold: float = 0.01) -> List[str]:
    """Return sensor column names whose std exceeds threshold."""
    stds = df[_SENSOR_COLS].std()
    return list(stds[stds > threshold].index)


def _add_rul(df: pd.DataFrame, rul_clip: int) -> pd.DataFrame:
    """Add a clipped RUL column to training data."""
    max_cycles = df.groupby("unit")["cycle"].max()
    df = df.copy()
    df["rul"] = df["unit"].map(max_cycles) - df["cycle"]
    df["rul"] = df["rul"].clip(upper=rul_clip)
    return df


def _rolling_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    windows: Tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """Compute rolling mean and std for each sensor, grouped by unit."""
    df = df.copy()
    for col in sensor_cols:
        for w in windows:
            grp = df.groupby("unit")[col]
            df[f"{col}_mean{w}"] = grp.transform(
                lambda s, w=w: s.rolling(w, min_periods=1).mean()
            )
            df[f"{col}_std{w}"] = grp.transform(
                lambda s, w=w: s.rolling(w, min_periods=1).std().fillna(0)
            )
    return df


def build_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window: int = 30,
    rul_clip: int = 125,
    rolling_windows: Tuple[int, ...] = (5, 10, 20),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    train_df        : raw training DataFrame from load_cmapss
    test_df         : raw test DataFrame from load_cmapss
    window          : not used for tabular models (reserved for LSTM)
    rul_clip        : clip RUL labels above this value
    rolling_windows : window sizes for rolling statistics

    Returns
    -------
    X_train : (n_train_samples, n_features)
    y_train : (n_train_samples,) — clipped RUL values
    X_test  : (n_test_engines, n_features) — last cycle of each test engine
    """
    active_sensors = _drop_low_variance(train_df)

    train_df = _add_rul(train_df, rul_clip)
    train_df = _rolling_features(train_df, active_sensors, rolling_windows)
    test_df  = _rolling_features(test_df,  active_sensors, rolling_windows)

    feature_cols = (
        active_sensors
        + _SETTING_COLS
        + [c for c in train_df.columns if "_mean" in c or "_std" in c]
    )
    # Keep only columns that exist after rolling (test has same structure).
    feature_cols = [c for c in feature_cols if c in train_df.columns and c in test_df.columns]

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["rul"].values.astype(np.float32)

    # For each test engine, take the last observed cycle.
    test_last = test_df.groupby("unit").last().reset_index()
    X_test = test_last[feature_cols].values.astype(np.float32)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return X_train, y_train, X_test
