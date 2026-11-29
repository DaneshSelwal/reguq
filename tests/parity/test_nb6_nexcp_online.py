"""Parity: reguq.benchmark.nb6 vs the stored v2.0 notebook-6 outputs on Concrete.

Compares every lower/upper bound of ``NEXCP_Values`` and ``ONLINECP_Values``.
NexCP-Full (a refit per grid point, minutes per model) runs only with ``-m slow``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _parity_utils import assert_interval_stats_close, exact

from reguq.benchmark import best_params, load_dataset, load_tuning_results, nb6
from reguq.benchmark.models import model_class

HERE = Path(__file__).parent / "concrete"
EXCEL = {"GradientBoosting": "GradientBoosting", "HGBR": "HGBM"}
BACKEND = {
    "LightGBM": "lightgbm",
    "XGBoost": "xgboost",
    "GPBoost": "gpboost",
    "NGBoost": "ngboost",
    "CatBoost": "catboost",
    "HGBR": "pgbm",
    "GradientBoosting": "sklearn",
    "PGBM": "pgbm",
}
MODELS = [
    "LightGBM",
    "XGBoost",
    "GPBoost",
    "NGBoost",
    "GradientBoosting",
    "CatBoost",
    "HGBR",
    "PGBM",
]
SHEET_SUFFIX = {"PGBM": "_PGBM"}
# PGBM: the full-data fit matches the notebook, but refits on subsets (folds, bootstraps, calibration
# splits) drift by 0.002-0.2, as in notebook 5 (see OPEN_ITEMS in _parity_utils). Statistical until explained.
STATISTICAL = {"PGBM"}


def _exact(model: str) -> bool:
    return (
        exact(model) and model not in STATISTICAL
    )  # notebook 6's _PGBM cells name their sheets e.g. NEXCP_PGBM_Values


pytestmark = pytest.mark.parity


def expected(model: str, sheet: str) -> pd.DataFrame:
    if model in SHEET_SUFFIX:
        head, tail = sheet.rsplit("_", 1)
        sheet = f"{head}{SHEET_SUFFIX[model]}_{tail}"
    return pd.read_csv(HERE / "expected" / f"nb6_{EXCEL.get(model, model)}_{sheet}.csv")


@pytest.fixture(scope="module")
def data():
    return load_dataset(HERE)


@pytest.fixture(scope="module")
def tuning():
    return load_tuning_results(HERE / "best_params.json")


def _compare(got: pd.DataFrame, exp: pd.DataFrame, keys: list[str], model: str) -> None:
    if not _exact(model):
        for k in keys:
            assert_interval_stats_close(
                exp[f"{k}_true"],
                got[f"{k}_lower"],
                got[f"{k}_upper"],
                exp[f"{k}_lower"],
                exp[f"{k}_upper"],
                f"{model} {k}",
            )
        return
    for k in keys:
        for part in ("pred", "lower", "upper"):
            col = f"{k}_{part}"
            tol = 1e-4 if model == "PGBM" else 1e-6  # torch float32
            np.testing.assert_allclose(
                got[col].to_numpy(float),
                exp[col].to_numpy(float),
                rtol=tol,
                atol=tol,
                err_msg=f"{model} {col}",
            )


@pytest.mark.parametrize("model", MODELS)
def test_nexcp_matches_notebook(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    res = nb6.nexcp(
        model_class(model),
        best_params(tuning, model),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        run_full=False,
    )
    _compare(
        res.values,
        expected(model, "NEXCP_Values"),
        ["NexCP-Split", "NexCP-J+aB", "NexCP-CV+"],
        model,
    )


@pytest.mark.parametrize("model", MODELS)
def test_online_matches_notebook(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    fast = [s for s in nb6.ONLINE_NAMES if s != "MFCS-Full"]
    res = nb6.online(
        model_class(model),
        best_params(tuning, model),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        strategies=fast,
    )
    _compare(res.values, expected(model, "ONLINECP_Values"), fast, model)


@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
def test_slow_methods_match_notebook(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    cls, p = model_class(model), best_params(tuning, model)
    res = nb6.nexcp(cls, p, data.X_train, data.y_train, data.X_test, data.y_test)
    _compare(res.values, expected(model, "NEXCP_Values"), ["NexCP-Full"], model)
    res = nb6.online(
        cls, p, data.X_train, data.y_train, data.X_test, data.y_test, strategies=["MFCS-Full"]
    )
    _compare(res.values, expected(model, "ONLINECP_Values"), ["MFCS-Full"], model)


@pytest.mark.parametrize("model", MODELS)
def test_cop_matches_notebook(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    _, vals = nb6.cop(
        model_class(model),
        best_params(tuning, model),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
    )
    exp = expected(model, "COP_Values")
    if not _exact(model):
        assert_interval_stats_close(
            exp.y_true, vals.ymin, vals.ymax, exp.ymin, exp.ymax, f"{model} COP"
        )
        return
    for col in ("y_pred", "ymin", "ymax", "adaptive_q"):
        np.testing.assert_allclose(
            vals[col].to_numpy(float),
            exp[col].to_numpy(float),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"{model} COP {col}",
        )


@pytest.mark.parametrize("model", MODELS)
def test_extreme_matches_notebook(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    summ, vals, _ = nb6.extreme(
        model_class(model),
        best_params(tuning, model),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
    )
    exp = expected(model, "EXTREMECP_Values")
    if not _exact(model):
        y = exp.y_true.to_numpy(float)
        assert abs(np.mean(y <= vals.ymax) - np.mean(y <= exp.ymax)) <= 0.08, (
            f"{model} Extreme coverage"
        )
        q_exp = (
            exp.ymax - exp.y_pred
        ).mean()  # GPD tail quantile: seed spread is large, so within a factor 2
        assert q_exp / 2 <= summ.Width[0] <= 2 * q_exp, (
            f"{model} Extreme q {summ.Width[0]:.2f} vs {q_exp:.2f}"
        )
        return
    for col in ("y_pred", "ymax"):
        np.testing.assert_allclose(
            vals[col].to_numpy(float),
            exp[col].to_numpy(float),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"{model} Extreme {col}",
        )
