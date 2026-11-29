"""Parity: reguq.benchmark.nb5 (no MAPIE / PUNCC needed) vs the stored v2.0 notebook-5 outputs on Concrete."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _parity_utils import LINUX_X86_ONLY, OPEN_ITEMS, assert_interval_stats_close, exact, linux_x86

from reguq.benchmark import best_params, load_dataset, load_tuning_results, nb5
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
    "TabNet": "pytorch_tabnet",
}
MODELS = list(BACKEND)
pytestmark = pytest.mark.parity


@pytest.fixture(scope="module")
def data():
    return load_dataset(HERE)


@pytest.fixture(scope="module")
def tuning():
    return load_tuning_results(HERE / "best_params.json")


def _expected(model: str, sheet: str) -> pd.DataFrame:
    suffix = (
        "_TabNet" if model == "TabNet" else ""
    )  # the notebook's TabNet cell names its sheets *_TabNet
    return pd.read_csv(HERE / "expected" / f"nb5_{EXCEL.get(model, model)}_{sheet}{suffix}.csv")


FLOAT32_MODELS = {"PGBM", "TabNet"}  # torch float32 predictions: compare at float32 precision


def _close(got: pd.DataFrame, exp: pd.DataFrame, cols: list[str], what: str) -> None:
    tol = 1e-4 if what.split()[0] in FLOAT32_MODELS else 1e-6
    for c in cols:
        np.testing.assert_allclose(
            got[c].to_numpy(float),
            exp[c].to_numpy(float),
            rtol=tol,
            atol=tol,
            err_msg=f"{what} {c}",
        )


@pytest.mark.parametrize("model", MODELS)
def test_mapie_strategies(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    if model in LINUX_X86_ONLY and not linux_x86():
        pytest.skip(
            f"{model}: training trajectory is CPU-architecture dependent (see _parity_utils)"
        )
    yp, iv = nb5.mapie_strategies(
        model_class(model), best_params(tuning, model), data.X_train, data.y_train, data.X_test
    )
    got = nb5.all_pred_values(data.y_test, yp, iv)
    exp = _expected(model, "all_pred_values")
    assert list(got.columns) == list(exp.columns)
    assert list(got["strategy"]) == list(exp["strategy"])
    if not exact(model):
        for s in exp["strategy"].unique():
            g, e = got[got.strategy == s], exp[exp.strategy == s]
            assert_interval_stats_close(e.y_true, g.ymin, g.ymax, e.ymin, e.ymax, f"{model} {s}")
        return
    for s in exp["strategy"].unique():
        g, e = (
            got[got.strategy == s].reset_index(drop=True),
            exp[exp.strategy == s].reset_index(drop=True),
        )
        if (model, s) in OPEN_ITEMS:
            _close(g, e, ["y_pred"], f"{model} {s}")
            assert_interval_stats_close(e.y_true, g.ymin, g.ymax, e.ymin, e.ymax, f"{model} {s}")
        else:
            _close(
                g, e, ["y_pred", "ymin", "ymax", "width", "is_covered", "residual"], f"{model} {s}"
            )


@pytest.mark.parametrize("model", MODELS)
def test_puncc_strategies(model, data, tuning):
    pytest.importorskip(BACKEND[model])
    if model == "TabNet":
        pytest.skip("no stored PUNCC_values sheet for TabNet")
    res = nb5.puncc_strategies(
        model_class(model), best_params(tuning, model), data.X_train, data.y_train, data.X_test
    )
    got = res.values(data.y_test)
    exp = _expected(model, "conformal_predictions_PUNCC_values")
    assert list(got.columns) == list(exp.columns)
    if not exact(model):
        for k in ("SplitCP", "CVPlus", "CQR"):
            assert_interval_stats_close(
                exp[f"{k}_true"],
                got[f"{k}_lower"],
                got[f"{k}_upper"],
                exp[f"{k}_lower"],
                exp[f"{k}_upper"],
                f"{model} {k}",
            )
        return
    for k in ("SplitCP", "CVPlus", "CQR"):
        if (model, k) in OPEN_ITEMS:
            assert_interval_stats_close(
                exp[f"{k}_true"],
                got[f"{k}_lower"],
                got[f"{k}_upper"],
                exp[f"{k}_lower"],
                exp[f"{k}_upper"],
                f"{model} {k}",
            )
        else:
            _close(got, exp, [f"{k}_pred", f"{k}_lower", f"{k}_upper"], f"{model} {k}")
