"""Notebook 4 (Probabilistic Distribution (CARD)), v2.0.

For each model: fit the tuned base model on the training rows, fit
:class:`reguq.benchmark.card.CARDRegressor` (hidden 128, T 1000, 5000 epochs,
1000 samples) guided by it, and write the same workbook as the notebook
(notebook 4 uses the notebook 3 helper cells unchanged).

CARD is a 60 000-step torch training on CPU; across CPU types (the notebooks
ran on Kaggle x86) float rounding differs, so CARD numbers agree
statistically, not to the last digit.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from . import _nb3_core as core
from .data import BenchmarkData
from .models import model_class

# model -> (workbook, model_name passed to CRPS, PIT, calibration)
WORKBOOKS = {
    "LightGBM": ("LightGBM.xlsx", ("LightGBM",) * 3),
    "XGBoost": ("XGBoost.xlsx", ("XGBoost",) * 3),
    "GPBoost": ("GPBoost.xlsx", ("GPBoost",) * 3),
    "NGBoost": ("NGBoost.xlsx", ("NGBoost",) * 3),
    "GradientBoosting": ("Gradient Boosting.xlsx", ("Gradient Boosting", "GBoosting", "GBoosting")),
    "CatBoost": ("CatBoost.xlsx", ("CatBoost",) * 3),
    "HGBR": ("HGBM.xlsx", ("HGBR",) * 3),
    "TabNet": ("TabNet.xlsx", ("TabNet",) * 3),
    "PGBM": ("PGBM.xlsx", ("PGBM",) * 3),
}
CARD_SETTINGS = {"hidden_dim": 128, "T": 1000, "epochs": 5000, "n_samples": 1000}


class TabNetMeanWrapper:
    """The notebook's TabNet guide: 200 epochs, patience 30, batch 1024 / 128."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def fit(self, X: Any, y: Any) -> TabNetMeanWrapper:
        self.model.fit(
            np.asarray(X),
            np.asarray(y).reshape(-1, 1),
            max_epochs=200,
            patience=30,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False,
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(np.asarray(X)).reshape(-1)


class _PGBMGuide:
    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, X: Any) -> np.ndarray:
        p = self.model.predict(X)
        return p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)


def base_model(model: str, params: dict, data: BenchmarkData) -> tuple[Any, bool]:
    """The fitted guide, and whether CARD gets numpy inputs (PGBM) instead of the DataFrames."""
    p = dict(params)
    if model == "NGBoost":
        from ngboost import NGBRegressor
        from ngboost.distns import Normal

        for k in ("Dist", "Score"):
            p.pop(k, None)
        m = NGBRegressor(Dist=Normal, **p)
        m.fit(data.X_train, data.y_train)
        return m, False
    if model == "TabNet":
        from pytorch_tabnet import TabNetRegressor

        return TabNetMeanWrapper(TabNetRegressor(**p)).fit(data.X_train, data.y_train), False
    if model == "PGBM":
        from pgbm.torch import PGBM

        from .models import _mse_objective, _rmse_metric

        for k in ("Dist", "Score"):
            p.pop(k, None)
        m = PGBM()
        m.train(
            (np.array(data.X_train), np.array(data.y_train)),
            objective=_mse_objective,
            metric=_rmse_metric,
            params=p,
        )
        return _PGBMGuide(m), True
    m = model_class(model)(**p)
    m.fit(data.X_train, data.y_train)
    return m, False


def card_distribution(
    model: str, params: dict, data: BenchmarkData, **card_kw: Any
) -> pd.DataFrame:
    """The notebook's ``Predictions`` table (``Mean``, ``StdDev``, ``Actual``) for CARD on ``model``."""
    from .card import CARDRegressor

    guide, numpy_in = base_model(model, params, data)
    card = CARDRegressor(base_model=guide, **{**CARD_SETTINGS, **card_kw})
    X_tr = np.array(data.X_train) if numpy_in else data.X_train
    X_te = np.array(data.X_test) if numpy_in else data.X_test
    card.fit(X_tr, np.array(data.y_train) if numpy_in else data.y_train)
    mean, std = card.predict(X_te)
    return pd.DataFrame({"Mean": mean, "StdDev": std, "Actual": np.asarray(data.y_test).ravel()})


def write_workbook(
    predictions: pd.DataFrame,
    data: BenchmarkData,
    model: str,
    folder: str,
    target_label: str = "Target",
) -> str:
    fname, (crps_name, pit_name, cal_name) = WORKBOOKS[model]
    path = os.path.join(folder, fname)
    core.TARGET_LABEL = target_label
    y = np.asarray(data.y_test).ravel()
    core.generate_and_save_plots(predictions, y, path)
    core.generate_and_save_crps_decomposition(
        predictions, y, path, model_name=crps_name, n_bins=data.n_bins
    )
    core.generate_and_save_pit_results(
        predictions, y, path, model_name=pit_name, n_bins=data.n_bins
    )
    core.generate_and_save_calibration_curve(
        predictions, y, path, model_name=cal_name, n_quantiles=10
    )
    return path


MATRIX_ORDER = [
    ("NGBoost", "NGBoost"),
    ("PGBM", "PGBM"),
    ("LightGBM", "LGBM"),
    ("XGBoost", "XGBoost"),
    ("TabNet", "TabNet"),
    ("HGBR", "HGBM"),
    ("CatBoost", "CatBoost"),
    ("GPBoost", "GPBoost"),
    ("GradientBoosting", "GradientBoosting"),
]


def matrix_evaluation(predictions: dict[str, pd.DataFrame], data: BenchmarkData, path: str) -> str:
    """``Matrix Evaluation.xlsx`` in the notebook's order (models missing from ``predictions`` are skipped)."""
    with pd.ExcelWriter(core._ensure_parent_dir(path), engine="xlsxwriter") as writer:
        for model, label in MATRIX_ORDER:
            if model in predictions:
                core.plot_metrics_and_save_to_excel(
                    writer, predictions[model], np.asarray(data.y_test).ravel(), label
                )
    return path
