"""Parity: notebook 3 (probabilistic distributions) vs the stored v2.0 Concrete ``Predictions`` sheets.

What can match, and how it is checked:

* PGBM (torch, float32; 100 sampled forecasts): every row, Mean to 1e-4 and StdDev to 1e-2.
* IBUG on LightGBM: Mean on every row to 1e-6 (the LightGBM fit is exact). StdDev is the spread of the
  k nearest training rows by an integer leaf-affinity count; ties are ordered differently on this
  CPU (11 of 95 rows differ), so StdDev is checked on summary statistics.
* Treeffuser (all five score models), NGBoost, IBUG on XGBoost: summary statistics only. Treeffuser's
  diffusion sampler amplifies tiny float differences in the tree score model; with LightGBM the
  result changes with the thread count and even between runs on the same machine. NGBoost and XGBoost
  are platform-dependent (see _parity_utils).

Summary statistics are mean Gaussian CRPS, mean StdDev and RMSE of Mean, each within ``SUMMARY_RTOL``
of the notebook (observed on macOS arm64: at most 16 %, XGBoost-Treeffuser).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reguq.benchmark import best_params, load_dataset, load_tuning_results, nb3

HERE = Path(__file__).parent / "concrete"
EXP = HERE / "expected"
pytestmark = pytest.mark.parity
SUMMARY_RTOL = 0.25

TREEFFUSER = {
    "LightGBM": "LGBM",
    "GPBoost": "GPBoost",
    "CatBoost": "CatBoost",
    "XGBoost": "XGB",
    "GradientBoosting": "GBoosting",
}
BACKEND = {
    "LightGBM": "lightgbm",
    "GPBoost": "gpboost",
    "CatBoost": "catboost",
    "XGBoost": "xgboost",
    "GradientBoosting": "sklearn",
}


@pytest.fixture(scope="module")
def data():
    return load_dataset(HERE)


@pytest.fixture(scope="module")
def tuning():
    return load_tuning_results(HERE / "best_params.json")


def _expected(stem: str) -> pd.DataFrame:
    return pd.read_csv(EXP / f"nb3_{stem}_Predictions.csv")


def _summary(df: pd.DataFrame) -> dict[str, float]:
    import properscoring as ps

    y = df["Actual"].to_numpy(float)
    mu, sd = df["Mean"].to_numpy(float), df["StdDev"].to_numpy(float)
    return {
        "crps": float(ps.crps_gaussian(y, mu, sd).mean()),
        "mean_sd": float(sd.mean()),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
    }


def _assert_summary_close(got: pd.DataFrame, exp: pd.DataFrame, what: str) -> None:
    pytest.importorskip("properscoring")
    a, b = _summary(got), _summary(exp)
    for k in a:
        assert abs(a[k] / b[k] - 1) <= SUMMARY_RTOL, (
            f"{what} {k}: {a[k]:.3f} vs notebook {b[k]:.3f}"
        )


def test_pgbm(data, tuning):
    pytest.importorskip("pgbm")
    got, exp = nb3.pgbm_distribution(best_params(tuning, "PGBM"), data), _expected("PGBM_Prob")
    np.testing.assert_allclose(got["Mean"], exp["Mean"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got["StdDev"], exp["StdDev"], rtol=1e-2, atol=1e-2)


def test_ibug_lightgbm(data, tuning):
    pytest.importorskip("reguq._vendor.ibug.parsers._tree32")
    got, exp = (
        nb3.ibug_distribution("LightGBM", best_params(tuning, "LightGBM"), data),
        _expected("LGBM_Prob"),
    )
    np.testing.assert_allclose(got["Mean"], exp["Mean"], rtol=1e-6, atol=1e-6)
    _assert_summary_close(got, exp, "IBUG LightGBM")


def test_ibug_xgboost(data, tuning):
    pytest.importorskip("reguq._vendor.ibug.parsers._tree32")
    got = nb3.ibug_distribution("XGBoost", best_params(tuning, "XGBoost"), data)
    _assert_summary_close(got, _expected("XGB_Prob"), "IBUG XGBoost")


def test_ngboost(data, tuning):
    pytest.importorskip("ngboost")
    got = nb3.ngboost_distribution(best_params(tuning, "NGBoost"), data)
    _assert_summary_close(got, _expected("NGBoost_Prob"), "NGBoost")


@pytest.mark.parametrize("model", list(TREEFFUSER))
def test_treeffuser(model, data, tuning):
    pytest.importorskip("jaxtyping")
    pytest.importorskip(BACKEND[model])
    got = nb3.treeffuser_distribution(model, best_params(tuning, model), data)
    _assert_summary_close(got, _expected(f"{TREEFFUSER[model]}_Prob_TF"), f"Treeffuser {model}")
