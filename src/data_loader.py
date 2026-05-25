"""
Data loader for the NASA C-MAPSS turbofan engine degradation dataset.

C-MAPSS file format (space-delimited, no header):
  col 0  : unit number
  col 1  : time in cycles
  col 2–4: operational settings 1–3
  col 5–25: sensor measurements 1–21
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

_COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_cmapss(
    subset: str = "FD001",
    data_dir: str | Path = "data/CMAPSS",
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Load one C-MAPSS subset.

    Parameters
    ----------
    subset   : one of {"FD001", "FD002", "FD003", "FD004"}
    data_dir : directory containing the raw .txt files

    Returns
    -------
    train_df  : DataFrame with columns as in _COLUMNS
    test_df   : DataFrame with the same columns (no ground-truth RUL)
    rul_true  : 1-D array of true RUL values for the *last cycle* of each
                test engine, shape (n_test_engines,)
    """
    data_dir = Path(data_dir)
    train_path = data_dir / f"train_{subset}.txt"
    test_path  = data_dir / f"test_{subset}.txt"
    rul_path   = data_dir / f"RUL_{subset}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. "
                "See data/README.md for download instructions."
            )

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=_COLUMNS)
    test_df  = pd.read_csv(test_path,  sep=r"\s+", header=None, names=_COLUMNS)
    rul_true = np.loadtxt(rul_path, dtype=np.float32)

    return train_df, test_df, rul_true
