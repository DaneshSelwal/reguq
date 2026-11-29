"""Notebook 5 (MAPIE and PUNCC conformal prediction), v2.0, without MAPIE or PUNCC.

The notebook runs MAPIE 0.6 (``SCP``, ``CV+``, ``J+aB``) and PUNCC 0.8
(``SplitCP``, ``CVPlus``, ``CQR``). The functions below reproduce what those
libraries compute, read from their source:

MAPIE 0.6 ``MapieRegressor``
    * the point prediction is always ``single_estimator_``: a clone fitted on
      *all* training rows (also for ``SCP``);
    * scores ``|y_i - y_hat_i|`` come from out-of-fold predictions (rows never
      held out are NaN and ignored);
    * lower bound = ``nanquantile(mu_i(x) - R_i, alpha, method="lower")``,
      upper bound = ``nanquantile(mu_i(x) + R_i, 1 - alpha, method="higher")``
      (no ``n + 1`` correction), with ``mu_i(x) = y_hat(x)`` for ``base`` and
      the model(s) that did not see row ``i`` for ``plus``.
PUNCC 0.8
    * ``SplitCP(train=True, random_state=0).fit(fit_ratio=0.5)``: fit rows are
      ``RandomState(0).rand(n) > 0.5``; the passed model is refitted in place
      on them; ``Q`` = ``inverted_cdf`` quantile of the scores plus ``+inf``;
    * ``CVPlus(K=5, random_state=0)``: ``KFold(5, shuffle=True, rs=0)``, bounds
      at level ``(1 - alpha)(1 + 1/n)``, ``inverted_cdf``; its point prediction
      is ``None``, so the notebook stores the SplitCP prediction;
    * ``CQR``: quantile models fitted on ``train_test_split(0.5, rs=0)``, score
      ``max(lo - y, y - hi)``, interval ``[lo - Q, hi + Q]``; the notebook
      stores the midpoint as the prediction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SEED = 123
STRATEGY_NAMES = {
    "SCP": "Split Conformal Prediction",
    "CV+": "Cross Validation +",
    "J+aB": "Jackknife+ after Bootstrapping",
}


def split_cv_fold(n: int, seed: int = SEED, calib_fraction: float = 0.5) -> np.ndarray:
    """The notebook's ``_split_cv``: -1 = fit, 0 = calibration."""
    fold = -np.ones(n, dtype=int)
    fold[np.random.RandomState(seed).permutation(n)[: int(round(calib_fraction * n))]] = 0
    return fold


def _clone(model_class: Any, params: dict) -> Any:
    return model_class(**params)


def _rows(X: Any, idx: np.ndarray) -> Any:
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def _pred(model: Any, X: Any) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).ravel()


# ---------------------------------------------------------------- MAPIE 0.6
class _quiet:
    def __enter__(self) -> None:
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc: Any) -> None:
        self._w.__exit__(*exc)


def mapie_splits(cv: Any, n: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Index splits as MAPIE 0.6 makes them: an int is ``KFold(cv)`` (no shuffle), ``("subsample", k, rs)``
    is ``Subsample(n_resamplings=k, random_state=rs)``, ``("split", seed)`` the notebook's ``_split_cv``,
    or any scikit-learn splitter."""
    from sklearn.model_selection import KFold
    from sklearn.utils import check_random_state, resample

    idx = np.arange(n)
    if isinstance(cv, int):
        return list(KFold(n_splits=cv).split(idx))
    if isinstance(cv, tuple) and cv[0] == "subsample":
        rs = check_random_state(cv[2])
        out = []
        for _ in range(cv[1]):
            tr = resample(idx, replace=True, n_samples=n, random_state=rs, stratify=None)
            out.append((tr, np.setdiff1d(idx, tr)))
        return out
    if isinstance(cv, tuple) and cv[0] == "split":
        fold = split_cv_fold(n, cv[1])
        return [(np.where(fold != 0)[0], np.where(fold == 0)[0])]
    return list(cv.split(idx))


def mapie_regressor(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    method: str = "plus",
    cv: Any = 5,
    alpha: Any = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """``MapieRegressor(model, method, cv).fit(X, y).predict(X_test, alpha)`` of MAPIE 0.6.

    Returns ``y_pred`` and bounds of shape ``(n_test, 2, n_alpha)``.
    """
    y = np.asarray(y_train, dtype=float).ravel()
    n = len(y)
    alphas = np.atleast_1d(np.asarray(alpha, dtype=float))
    single = _clone(model_class, params)
    single.fit(X_train, y_train)
    yhat = _pred(single, X_test)
    if method == "naive":
        R = np.abs(y - _pred(single, X_train))
        mu_lo = mu_hi = yhat[:, None]
    else:
        splits = mapie_splits(cv, n)
        pred_matrix = np.full((n, len(splits)), np.nan)
        k = np.full((n, len(splits)), np.nan)
        test_preds = []
        for j, (tr, va) in enumerate(splits):
            m = _clone(model_class, params)
            m.fit(_rows(X_train, tr), y[tr])
            if len(va):
                pred_matrix[va, j] = _pred(m, _rows(X_train, va))
            k[va, j] = 1
            if method != "base":
                test_preds.append(_pred(m, X_test))
        with _quiet():
            R = np.abs(y - np.nanmean(pred_matrix, axis=1))
        if method == "base":
            mu_lo = mu_hi = yhat[:, None]
        else:
            K = np.nan_to_num(k, nan=0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = np.column_stack(test_preds) @ (K / K.sum(axis=1, keepdims=True)).T
            if method == "minmax":
                mu_lo, mu_hi = np.min(mu, axis=1, keepdims=True), np.max(mu, axis=1, keepdims=True)
            else:
                mu_lo = mu_hi = mu
    with _quiet():
        lo = np.column_stack(
            [np.nanquantile(mu_lo - R[None, :], a, axis=1, method="lower") for a in alphas]
        )
        hi = np.column_stack(
            [np.nanquantile(mu_hi + R[None, :], 1 - a, axis=1, method="higher") for a in alphas]
        )
    return yhat, np.stack([lo, hi], axis=1)


NOTEBOOK_STRATEGIES = {
    "SCP": ("base", ("split", SEED)),
    "CV+": ("plus", 10),
    "J+aB": ("plus", ("subsample", 50, SEED)),
}


# notebook 5's ``conformal_predictions_MAPIE_tabnet``: CV+ with 5 folds, ``verbose`` dropped
TABNET_STRATEGIES = {**NOTEBOOK_STRATEGIES, "CV+": ("plus", 5)}


def mapie_strategies(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    alpha: float = 0.1,
    strategies: tuple[str, ...] = ("SCP", "CV+", "J+aB"),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``y_pred`` and ``(n_test, 2)`` intervals per strategy, as notebook 5's MAPIE cell
    (its TabNet variant for TabNet)."""
    y_pred: dict[str, np.ndarray] = {}
    iv: dict[str, np.ndarray] = {}
    table = NOTEBOOK_STRATEGIES
    if "TabNet" in getattr(model_class, "__name__", ""):
        table = TABNET_STRATEGIES
        params = {k: v for k, v in params.items() if k != "verbose"}
        X_train, y_train, X_test = np.array(X_train), np.array(y_train), np.array(X_test)
    for s in strategies:
        method, cv = table[s]
        y_pred[s], b = mapie_regressor(
            model_class, params, X_train, y_train, X_test, method, cv, alpha
        )
        iv[s] = b[:, :, 0]
    return y_pred, iv


def all_pred_values(y_test: Any, y_pred: dict, iv: dict) -> pd.DataFrame:
    """The notebook's ``all_pred_values`` sheet (one block of rows per strategy)."""
    y = np.asarray(y_test).ravel()
    frames = []
    for s in y_pred:
        lo, hi = iv[s][:, 0], iv[s][:, 1]
        frames.append(
            pd.DataFrame(
                {
                    "sample_index": np.arange(len(y)),
                    "strategy": s,
                    "y_true": y,
                    "y_pred": y_pred[s],
                    "ymin": lo,
                    "ymax": hi,
                    "width": hi - lo,
                    "is_covered": ((y >= lo) & (y <= hi)).astype(int),
                    "residual": y - y_pred[s],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- PUNCC 0.8
def _puncc_q(scores: np.ndarray, alpha: float) -> float:
    return float(np.quantile(np.r_[scores, np.inf], 1 - alpha, method="inverted_cdf"))


@dataclass
class PunccResult:
    split: tuple[np.ndarray, np.ndarray, np.ndarray]
    cvplus: tuple[np.ndarray, np.ndarray]
    cqr: tuple[np.ndarray, np.ndarray, np.ndarray]

    def values(self, y_test: Any) -> pd.DataFrame:
        """The notebook's ``conformal_predictions_PUNCC_values`` sheet."""
        y = np.asarray(y_test).reshape(-1)
        sp, sl, su = self.split
        cl, cu = self.cvplus
        qp, ql, qu = self.cqr
        return pd.DataFrame(
            {
                "SplitCP_true": y,
                "SplitCP_pred": sp,
                "SplitCP_lower": sl,
                "SplitCP_upper": su,
                "CVPlus_true": y,
                "CVPlus_pred": sp,
                "CVPlus_lower": cl,
                "CVPlus_upper": cu,
                "CQR_true": y,
                "CQR_pred": qp,
                "CQR_lower": ql,
                "CQR_upper": qu,
            }
        )


def puncc_strategies(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    alpha: float = 0.1,
    quantile_model: Any = None,
) -> PunccResult:
    """SplitCP, CVPlus and CQR as notebook 5's ``conformal_predictions_PUNCC``.

    ``quantile_model(q)`` must return an unfitted model for quantile ``q``
    (the notebook's ``QuantileModel``); defaults to
    :class:`reguq.benchmark.models.NotebookQuantileModel`.
    """
    from sklearn.model_selection import KFold, train_test_split

    from .models import NotebookQuantileModel

    y = np.asarray(y_train, dtype=float).ravel()
    n = len(y)
    model = _clone(model_class, params)
    model.fit(X_train, y_train)  # the notebook fits once; SplitCP then refits in place

    # SplitCP
    fit = np.random.RandomState(0).rand(n) > 0.5
    fit_idx, cal_idx = np.where(fit)[0], np.where(~fit)[0]
    model.fit(_rows(X_train, fit_idx), y[fit_idx])
    q = _puncc_q(np.abs(y[cal_idx] - _pred(model, _rows(X_train, cal_idx))), alpha)
    sp = _pred(model, X_test)
    split = (sp, sp - q, sp + q)

    # CVPlus (each fold gets a deep copy of the model as left by SplitCP)
    lo_parts: list[np.ndarray] = []
    hi_parts: list[np.ndarray] = []
    for tr, ca in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
        m = copy.deepcopy(model)
        m.fit(_rows(X_train, tr), y[tr])
        r = np.abs(y[ca] - _pred(m, _rows(X_train, ca)))
        p = _pred(m, X_test)[:, None]
        lo_parts.append(p - r[None, :])
        hi_parts.append(p + r[None, :])
    lo_all, hi_all = np.concatenate(lo_parts, axis=1), np.concatenate(hi_parts, axis=1)
    level = (1 - alpha) * (1 + 1 / n)
    cvplus = (
        -np.quantile(-lo_all, level, axis=1, method="inverted_cdf"),
        np.quantile(hi_all, level, axis=1, method="inverted_cdf"),
    )

    # CQR
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y, test_size=0.5, random_state=0)
    make = quantile_model or (lambda qq: NotebookQuantileModel(model_class, params, qq))
    upper, lower = make(1 - alpha / 2), make(alpha / 2)
    upper.fit(X_fit, y_fit)
    lower.fit(X_fit, y_fit)
    s = np.maximum(_pred(lower, X_cal) - y_cal, y_cal - _pred(upper, X_cal))
    Q = _puncc_q(s, alpha)
    ql, qu = _pred(lower, X_test) - Q, _pred(upper, X_test) + Q
    cqr = (0.5 * (ql + qu), ql, qu)
    return PunccResult(split, cvplus, cqr)
