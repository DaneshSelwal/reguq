"""Data loading exactly as in the benchmark notebooks.

Every notebook reads ``train.csv`` / ``test.csv`` with the target in the last
column and z-scores the features with a ``StandardScaler`` fitted on the
training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class BenchmarkData:
    X_train: np.ndarray
    y_train: pd.Series
    X_test: np.ndarray
    y_test: pd.Series
    feature_names: list[str]
    target_name: str
    X_test_raw: pd.DataFrame | None = None  # the notebooks' ``x_test`` (unscaled test features)

    @property
    def n_bins(self) -> int:
        """FIX D4 of the notebooks: bins for binned metrics follow the test-set size."""
        return max(2, min(10, len(self.y_test) // 10))

    @property
    def cop_burnin(self) -> int:
        """FIX D5 of the notebooks: COP burn-in follows the test-set size."""
        return min(50, len(self.y_test) // 2)


def load_dataset(
    folder: str | Path, train: str = "train.csv", test: str = "test.csv", scale: bool = True
) -> BenchmarkData:
    """Read ``train``/``test`` from ``folder``; the last column is the target."""
    folder = Path(folder)
    tr = pd.read_csv(folder / train)
    te = pd.read_csv(folder / test)
    X_train, y_train = tr.iloc[:, :-1], tr.iloc[:, -1]
    X_test, y_test = te.iloc[:, :-1], te.iloc[:, -1]
    if scale:
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_train)
        Xte = sc.transform(X_test)
    else:
        Xtr, Xte = X_train.to_numpy(float), X_test.to_numpy(float)
    return BenchmarkData(
        Xtr, y_train, Xte, y_test, list(X_train.columns), str(tr.columns[-1]), X_test.copy()
    )
