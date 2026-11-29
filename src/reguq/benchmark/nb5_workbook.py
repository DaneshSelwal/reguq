"""Notebook 5's workbook (``<Model>.xlsx`` in ``conformal_predictions_mapie_puncc``).

Sheets in the notebook's order: ``Sheet1`` (empty, from the notebook's
``_ensure_excel_file``), ``conformal_predictions_MAPIE`` (plot),
``all_pred_values``, ``conformal_predictions_PUNCC`` (plot),
``conformal_predictions_PUNCC_values``, ``prediction_MAPIE_analysis_1`` and
``prediction_MAPIE_analysis_2`` (plots). The value sheets come from
:mod:`reguq.benchmark.nb5`; the plots show the same quantities as the
notebook's figures.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from . import nb5
from .data import BenchmarkData
from .excel import NotebookWorkbook


def _interval_panels(
    y: np.ndarray,
    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    title: str,
    label: str,
) -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(series)
    fig, axs = plt.subplots(k, 1, figsize=(12, 3.6 * k), squeeze=False)
    idx = np.arange(len(y))
    for ax, (name, (pred, lo, hi)) in zip(axs[:, 0], series.items(), strict=True):
        cov = np.mean((y >= lo) & (y <= hi))
        ax.fill_between(idx, lo, hi, alpha=0.3, label="Prediction interval")
        ax.plot(idx, pred, lw=1.2, label="Prediction")
        ax.scatter(idx, y, s=10, c="k", label=f"Actual {label}")
        ax.set_title(f"{name}  (coverage {cov:.1%}, mean width {np.mean(hi - lo):.3f})")
        ax.set_xlabel("Sample Number")
        ax.set_ylabel(label)
        ax.legend(loc="upper left", fontsize="small", bbox_to_anchor=(1.01, 1))
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _analysis_figures(
    model_cls: Any, params: dict, data: BenchmarkData, label: str, suptitle: str
) -> tuple[Any, Any]:
    """The two figures of the notebook's ``prediction_MAPIE_analysis``."""
    import matplotlib.pyplot as plt
    from sklearn.model_selection import KFold

    alphas = np.arange(0.05, 1, 0.05)
    a_i = int(np.argmin(np.abs(alphas - 0.1)))
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    yp_te, pis_te = nb5.mapie_regressor(
        model_cls, params, data.X_train, data.y_train, data.X_test, "plus", cv, alphas
    )
    yp_tr, pis_tr = nb5.mapie_regressor(
        model_cls, params, data.X_train, data.y_train, data.X_train, "plus", cv, alphas
    )
    y_tr, y_te = np.asarray(data.y_train, float), np.asarray(data.y_test, float)
    fig1, (a1, a2, a3) = plt.subplots(1, 3, figsize=(20, 6))
    for y, p, b, nm in ((y_tr, yp_tr, pis_tr, "train"), (y_te, yp_te, pis_te, "test")):
        lo, hi = b[:, 0, a_i], b[:, 1, a_i]
        a1.errorbar(y, p, yerr=(np.abs(p - lo), np.abs(hi - p)), fmt=".", alpha=0.8, label=nm)
        a2.scatter(y, hi - lo, marker=".", alpha=0.8, label=nm)
    a1.plot([y_tr.min(), y_tr.max()], [y_tr.min(), y_tr.max()], color="gray", alpha=0.5)
    w = np.r_[pis_tr[:, 1, a_i] - pis_tr[:, 0, a_i], pis_te[:, 1, a_i] - pis_te[:, 0, a_i]]
    kind = np.array(["train"] * len(y_tr) + ["test"] * len(y_te))
    o = np.argsort(w)
    for nm in ("train", "test"):
        sel = kind[o] == nm
        a3.scatter(np.arange(len(w))[sel], w[o][sel], marker=".", alpha=0.8, label=nm)
    a1.set(
        title=f"Actual vs Predicted {label}", xlabel=f"Actual {label}", ylabel=f"Predicted {label}"
    )
    a2.set(
        title=f"Prediction interval width vs Actual {label}",
        xlabel=f"Actual {label}",
        ylabel="Interval width",
    )
    a3.set(title="Ordered prediction interval width", xlabel="Order", ylabel="Interval width")
    for a in (a1, a2, a3):
        a.legend(loc="upper left", fontsize="small")
    fig1.suptitle(suptitle, size=20)

    strategies = {
        "naive": ("naive", None),
        "cv": ("base", 5),
        "cv_plus": ("plus", 5),
        "cv_minmax": ("minmax", 5),
        "jackknife_plus_ab": ("plus", ("subsample", 20, None)),
    }
    fig2, ax = plt.subplots(figsize=(8, 6))
    for name, (method, cvs) in strategies.items():
        _, b = nb5.mapie_regressor(
            model_cls, params, data.X_train, data.y_train, data.X_test, method, cvs, alphas
        )
        cov = [np.mean((y_te >= b[:, 0, i]) & (y_te <= b[:, 1, i])) for i in range(len(alphas))]
        ax.plot(1 - alphas, cov, label=name)
    ax.plot([0, 1], [0, 1], ls="--", c="gray")
    ax.set(xlabel="Target coverage (1 - alpha)", ylabel="Effective coverage", title=suptitle)
    ax.legend()
    return fig1, fig2


def write(
    model: str,
    model_cls: Any,
    params: dict,
    data: BenchmarkData,
    path: str,
    label: str = "Target",
    alpha: float = 0.1,
) -> str:
    if not os.path.exists(path):  # the notebook's _ensure_excel_file
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pd.DataFrame().to_excel(path)
    y = np.asarray(data.y_test, dtype=float).ravel()
    # notebook 5 writes TabNet from its own cell, whose sheet names carry the model name
    tab = model == "TabNet"
    names = {
        "mapie": "conformal_predictions_MAPIE_TabNet" if tab else "conformal_predictions_MAPIE",
        "values": "all_pred_values_TabNet" if tab else "all_pred_values",
        "puncc": "conformal_predictions_PUNCC_TabNet" if tab else "conformal_predictions_PUNCC",
        "puncc_values": "conformal_predictions_PUNCC_TabNet_values"
        if tab
        else "conformal_predictions_PUNCC_values",
        "analysis": "prediction_MAPIE_analysis_tabnet_" if tab else "prediction_MAPIE_analysis_",
    }

    yp, iv = nb5.mapie_strategies(model_cls, params, data.X_train, data.y_train, data.X_test, alpha)
    wb = NotebookWorkbook(path)
    wb.image(
        names["mapie"],
        _interval_panels(
            y, {nb5.STRATEGY_NAMES[s]: (yp[s], iv[s][:, 0], iv[s][:, 1]) for s in yp}, model, label
        ),
    )
    wb.table(names["values"], nb5.all_pred_values(data.y_test, yp, iv))

    pr = nb5.puncc_strategies(model_cls, params, data.X_train, data.y_train, data.X_test, alpha)
    wb.image(
        names["puncc"],
        _interval_panels(
            y,
            {
                "Split Conformal Prediction": pr.split,
                "Cross Validation Plus": (pr.split[0], *pr.cvplus),
                "Conformalized Quantile Regression": pr.cqr,
            },
            model,
            label,
        ),
    )
    wb.table(names["puncc_values"], pr.values(data.y_test))

    f1, f2 = _analysis_figures(model_cls, params, data, label, f"{model} Prediction Intervals")
    wb.image(names["analysis"] + "1", f1)
    wb.image(names["analysis"] + "2", f2)
    return str(wb.save())
