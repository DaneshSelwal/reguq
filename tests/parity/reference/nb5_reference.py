"""Reference re-run of notebook 5 (Conformal Predictions (MAPIE, PUNCC)), v2.0, without plots.

The code below is the notebook's own logic (MAPIE 0.6 / PUNCC 0.8), copied from
``conformal_predictions_mapie_puncc/Conformal Predictions(MAPIE,PUNCC).ipynb`` with plotting and
Excel-image code removed. It is used only to check that the local environment reproduces the
stored Kaggle outputs before reguq is compared with them.

    python nb5_reference.py <dataset_dir> <model> [<model> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit, train_test_split
from sklearn.preprocessing import StandardScaler

ALPHA = 0.1
SEED = 123


def load(dataset_dir: Path):
    tr = pd.read_csv(dataset_dir / "train.csv")
    te = pd.read_csv(dataset_dir / "test.csv")
    X_train, y_train = tr.iloc[:, :-1], tr.iloc[:, -1]
    X_test, y_test = te.iloc[:, :-1], te.iloc[:, -1]
    sc = StandardScaler()
    return sc.fit_transform(X_train), y_train, sc.transform(X_test), y_test


NOTEBOOK_KEYS = {
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "GPBoost": "GPBoost",
    "NGBoost": "NGBoost",
    "GradientBoosting": "Gradient Boosting",
    "HGBR": "HistGradientBoosting",
    "CatBoost": "CatBoost",
    "TabNet": "TabNet",
    "PGBM": "PGBM",
}


def best_params(results: dict, model_name: str) -> dict:
    """Notebook ``get_best_model_params``: lowest best_score over the pruners of one model.

    best_params.json keys are "<model> | <pruner>" (the pickle used tuple keys)."""
    key = NOTEBOOK_KEYS[model_name]
    entries = {k: v for k, v in results.items() if k.split(" | ")[0] == key}
    return min(entries.items(), key=lambda kv: kv[1]["best_score"])[1]["best_params"]


def model_class(name: str):
    if name == "LightGBM":
        from lightgbm import LGBMRegressor

        return LGBMRegressor
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor
    if name == "GPBoost":
        from gpboost import GPBoostRegressor

        return GPBoostRegressor
    if name == "NGBoost":
        from ngboost import NGBRegressor

        return NGBRegressor
    if name == "GradientBoosting":
        from sklearn.ensemble import GradientBoostingRegressor

        return GradientBoostingRegressor
    if name == "CatBoost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor
    if name == "HGBR":
        from pgbm.sklearn import HistGradientBoostingRegressor  # the notebook's HGBR is pgbm's

        return HistGradientBoostingRegressor
    raise KeyError(name)


def _split_cv(n, seed, calib_fraction=0.5):
    fold = -np.ones(n, dtype=int)
    fold[np.random.RandomState(seed).permutation(n)[: int(round(calib_fraction * n))]] = 0
    return PredefinedSplit(fold)


def mapie_part(cls, params, X_train, y_train, X_test):
    from mapie.regression import MapieRegressor
    from mapie.subsample import Subsample

    np.random.seed(SEED)
    strategies = {
        "SCP": {"method": "base", "cv": _split_cv(len(X_train), SEED)},
        "CV+": {"method": "plus", "cv": 10},
        "J+aB": {"method": "plus", "cv": Subsample(n_resamplings=50, random_state=SEED)},
    }
    out = {}
    for s, kw in strategies.items():
        m = MapieRegressor(cls(**params), **kw).fit(X_train, y_train)
        yp, pis = m.predict(X_test, alpha=ALPHA)
        out[s] = (np.asarray(yp).ravel(), pis[:, 0, 0], pis[:, 1, 0])
    return out


def puncc_part(cls, params, X_train, y_train, X_test, quantile_model):
    from deel.puncc.api.prediction import BasePredictor, DualPredictor
    from deel.puncc.regression import CQR, CVPlus, SplitCP

    model = cls(**params)
    model.fit(X_train, y_train)
    base = BasePredictor(model, is_trained=True)
    split = SplitCP(base, train=True, random_state=0)
    split.fit(X=X_train, y=y_train, fit_ratio=0.5)
    sp = split.predict(X_test, alpha=ALPHA)
    cvp = CVPlus(base, K=5, random_state=0)
    cvp.fit(X=X_train, y=y_train)
    cv = cvp.predict(X_test, alpha=ALPHA)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y_train, test_size=0.5, random_state=0)
    up = quantile_model(cls, params, 1 - ALPHA / 2).fit(X_fit, y_fit)
    lo = quantile_model(cls, params, ALPHA / 2).fit(X_fit, y_fit)
    cqr = CQR(DualPredictor([lo, up], is_trained=[True, True]), train=False)
    cqr.fit(X_calib=X_cal, y_calib=y_cal)
    _, ql, qu = cqr.predict(X_test, alpha=ALPHA)
    return {
        "SplitCP": (sp[0], sp[1], sp[2]),
        "CVPlus": (sp[0], cv[1], cv[2]),  # notebook exports the SplitCP prediction as CVPlus_pred
        "CQR": (0.5 * (ql + qu), ql, qu),
    }


def main() -> None:
    from reguq.benchmark.models import (
        NotebookQuantileModel,  # same logic as the notebook's QuantileModel
    )

    ddir = Path(sys.argv[1])
    X_train, y_train, X_test, y_test = load(ddir)
    results = json.loads((ddir / "best_params.json").read_text())
    for name in sys.argv[2:]:
        cls, params = model_class(name), best_params(results, name)
        res = {
            "mapie": mapie_part(cls, params, X_train, y_train, X_test),
            "puncc": puncc_part(cls, params, X_train, y_train, X_test, NotebookQuantileModel),
        }
        y = y_test.to_numpy()
        for lib, d in res.items():
            for s, (_yp, lo, hi) in d.items():
                print(
                    f"{name:10s} {lib:5s} {s:8s} cov={np.mean((y >= lo) & (y <= hi)):.6f} "
                    f"width={np.mean(hi - lo):.6f}"
                )


if __name__ == "__main__":
    main()
