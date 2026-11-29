"""Notebook 3 (Probabilistic Distribution), v2.0.

Each ``*_distribution`` function returns the notebook's ``Predictions`` table
(``Mean``, ``StdDev``, ``Actual``); :func:`write_workbook` then writes the
notebook's workbook for it (prediction plots, ``CRPS_Summary_<m>``,
``CRPS_Bins_<m>``, ``PIT_*``, ``Calibration_*``) through the notebook's own
helper functions (:mod:`reguq.benchmark._nb3_core`).

Order matters as in the notebook: the PGBM cell turns the data into numpy
arrays, and the IBUG cells split 30 % of the training rows off as validation
(``train_test_split(..., 0.3, random_state=42)``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _nb3_core as core
from .data import BenchmarkData

# Treeffuser score-model name and extra settings per notebook model
TREEFFUSER = {
    "GPBoost": ("gpboost", {"verbose": -1}),
    "GradientBoosting": ("gradient_boosting", {}),
    "CatBoost": ("catboost", {}),
    "XGBoost": ("xgboost", {"verbose": -1}),
    "LightGBM": ("lightgbm", {"verbose": -1}),
}
# Workbook file name and the model_name passed to (CRPS, PIT, calibration), as in the notebook
WORKBOOKS = {
    "NGBoost": ("NGBoost_Prob.xlsx", ("NGBoost",) * 3),
    "PGBM": ("PGBM_Prob.xlsx", ("PGBM",) * 3),
    "GPBoost_TF": ("GPBoost_Prob_TF.xlsx", ("GPBoost",) * 3),
    "GradientBoosting_TF": (
        "GBoosting_Prob_TF.xlsx",
        ("Gradient Boosting", "GBoosting", "GBoosting"),
    ),
    "CatBoost_TF": ("CatBoost_Prob_TF.xlsx", ("CatBoost",) * 3),
    "XGBoost_TF": ("XGB_Prob_TF.xlsx", ("XGBoost",) * 3),
    "LightGBM_TF": ("LGBM_Prob_TF.xlsx", ("LightGBM",) * 3),
    "LightGBM_IBUG": ("LGBM_Prob.xlsx", None),  # the notebook writes only the prediction sheets
    "XGBoost_IBUG": ("XGB_Prob.xlsx", None),
}


def _frame(mean: Any, std: Any, actual: Any) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mean": np.asarray(mean).ravel(),
            "StdDev": np.asarray(std).ravel(),
            "Actual": np.asarray(actual).ravel(),
        }
    )


def ngboost_distribution(params: dict, data: BenchmarkData) -> pd.DataFrame:
    from ngboost import NGBRegressor
    from ngboost.distns import Normal

    p = {k: v for k, v in params.items() if k not in ("Dist", "Score")}
    m = NGBRegressor(Dist=Normal, **p)
    m.fit(data.X_train, data.y_train)
    d = m.pred_dist(data.X_test)
    return _frame(d.loc, d.scale, data.y_test)


def pgbm_distribution(params: dict, data: BenchmarkData) -> pd.DataFrame:
    from pgbm.torch import PGBM

    from .models import _mse_objective, _rmse_metric

    p = {k: v for k, v in params.items() if k not in ("Dist", "Score")}
    m = PGBM()
    m.train(
        (np.array(data.X_train), np.array(data.y_train)),
        objective=_mse_objective,
        metric=_rmse_metric,
        params=p,
    )
    d = m.predict_dist(np.array(data.X_test))
    d = d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
    return _frame(d.mean(axis=0), d.std(axis=0), data.y_test)


def treeffuser_distribution(
    model: str, params: dict, data: BenchmarkData, n_samples: int = 200, seed: int = 42
) -> pd.DataFrame:
    """Treeffuser (the project's fork) with a ``model`` score engine; mean/std of 200 samples."""
    from reguq._vendor.treeffuser import Samples, Treeffuser
    from reguq._vendor.treeffuser._score_models import TreeBasedScoreModel

    name, extra = TREEFFUSER[model]
    mp = {**params, "loss": "squared_error"} if model == "GradientBoosting" else params
    engine = TreeBasedScoreModel(model_name=name, model_params=mp, seed=seed, **extra)
    tf = Treeffuser(score_model=engine, seed=seed)
    tf.fit(np.array(data.X_train), np.array(data.y_train))
    s = Samples(tf.sample(np.array(data.X_test), n_samples=n_samples, verbose=False))
    return _frame(s.sample_mean(), s.sample_std(), data.y_test)


def ibug_distribution(model: str, params: dict, data: BenchmarkData) -> pd.DataFrame:
    """IBUG on LightGBM or XGBoost, fitted on 70 % of train (30 % validation, seed 42)."""
    from sklearn.model_selection import train_test_split

    from reguq._vendor.ibug import IBUGWrapper

    X_tr, X_val, y_tr, y_val = train_test_split(
        np.array(data.X_train), np.array(data.y_train), test_size=0.3, random_state=42
    )
    p = dict(params)
    if model == "LightGBM":
        from lightgbm import LGBMRegressor as cls

        p.update(reg_alpha=0, class_weight=None, boosting_type="gbdt")
    elif model == "XGBoost":
        from xgboost import XGBRegressor as cls

        p.update(reg_alpha=0, scale_pos_weight=1, base_score=0.5)
    else:
        raise ValueError("IBUG is run for LightGBM and XGBoost only")
    m = cls(**p)
    m.fit(X_tr, y_tr)
    prob = IBUGWrapper().fit(m, X_tr, y_tr, X_val=X_val, y_val=y_val)
    loc, scale = prob.pred_dist(np.array(data.X_test))
    return _frame(loc, scale, data.y_test)  # FIX P2: scale is already a standard deviation


def write_workbook(
    predictions: pd.DataFrame,
    data: BenchmarkData,
    key: str,
    folder: str,
    target_label: str = "Target",
) -> str:
    """The notebook's workbook for one run (``key`` from :data:`WORKBOOKS`)."""
    import os

    fname, names = WORKBOOKS[key]
    path = os.path.join(folder, fname)
    core.TARGET_LABEL = target_label
    y = np.asarray(data.y_test).ravel()
    core.generate_and_save_plots(predictions, y, path)
    if names is not None:
        crps_name, pit_name, cal_name = names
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


def matrix_evaluation(predictions: dict[str, pd.DataFrame], data: BenchmarkData, path: str) -> str:
    """``Matrix Evaluation.xlsx``: one block per run, in the notebook's order of keys."""
    with pd.ExcelWriter(core._ensure_parent_dir(path), engine="xlsxwriter") as writer:
        for name, df in predictions.items():
            core.plot_metrics_and_save_to_excel(writer, df, np.asarray(data.y_test).ravel(), name)
    return path
