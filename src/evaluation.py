"""
Evaluation metrics for RUL prediction.

Implements both the standard RMSE and the asymmetric NASA scoring function,
which penalises late predictions (d > 0) more severely than early ones (d < 0).
"""
from __future__ import annotations

import numpy as np


def rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    NASA asymmetric scoring function.

    d = y_pred - y_true  (positive → late prediction; negative → early)

    s_i = exp(-d/13) - 1   if d < 0
    s_i = exp( d/10) - 1   if d >= 0

    Lower is better; a perfect predictor scores 0.
    """
    d = y_pred - y_true
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(s))


def evaluate(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Compute RMSE and NASA score, optionally print a summary.

    Parameters
    ----------
    y_pred  : predicted RUL values, shape (n,)
    y_true  : ground-truth RUL values, shape (n,)
    verbose : print results to stdout

    Returns
    -------
    dict with keys "rmse" and "nasa_score"
    """
    results = {
        "rmse":       rmse(y_pred, y_true),
        "nasa_score": nasa_score(y_pred, y_true),
    }
    if verbose:
        print(f"RMSE       : {results['rmse']:.4f}")
        print(f"NASA Score : {results['nasa_score']:.2f}")
    return results
