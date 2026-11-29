"""Notebook 6 (Conformal Predictions (NEXCP, Adaptive CP, MFCS)), v2.0: NexCP and online methods.

:func:`nexcp` and :func:`online` reproduce ``conformal_predictions_NEXCP`` and
``conformal_predictions_online_super``: the same strategies, seeds and
summary/values tables (``NEXCP_Summary``/``NEXCP_Values``,
``ONLINECP_Summary``/``ONLINECP_Values``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import _nb6_core as core

SEED = 123

NEXCP_NAMES = {
    "NexCP-Split": "NexCP Split",
    "NexCP-Full": "NexCP Full",
    "NexCP-J+aB": "NexCP Jackknife+ aB",
    "NexCP-CV+": "NexCP CV+",
}
ONLINE_NAMES = {
    "Online-Split": "Online Split",
    "Online-CV+": "Online CV+",
    "Online-J+aB": "Online Jackknife+ aB",
    "SAOCP": "SAOCP",
    "SF-OGD": "SF-OGD",
    "FACI": "FACI",
    "ACI": "ACI",
    "MFCS-Split": "MFCS Split",
    "MFCS-Full": "MFCS Full",
}


@dataclass
class StageResult:
    """Point predictions, intervals and notes per strategy, plus the notebook's two tables."""

    y_pred: dict[str, np.ndarray]
    intervals: dict[str, np.ndarray]
    notes: dict[str, str]
    summary: pd.DataFrame
    values: pd.DataFrame


def _values(y_true: np.ndarray, y_pred: dict, intervals: dict, keys: list[str]) -> pd.DataFrame:
    cols: dict[str, Any] = {}
    for s in keys:
        cols[f"{s}_true"] = y_true
        cols[f"{s}_pred"] = y_pred[s]
        cols[f"{s}_lower"] = intervals[s][:, 0]
        cols[f"{s}_upper"] = intervals[s][:, 1]
    return pd.DataFrame(cols)


def nexcp(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    alpha: float = 0.1,
    decay: float = 0.99,
    n_folds: int = 5,
    n_bootstrap: int = 50,
    full_grid_size: int = 50,
    run_full: bool = True,
    label: str = "",
) -> StageResult:
    """NexCP split / full / J+aB / CV+ with weights ``decay**(n-i)`` (``conformal_predictions_NEXCP``)."""
    np.random.seed(SEED)
    X_tr, y_tr, X_te = np.asarray(X_train), np.asarray(y_train).ravel(), np.asarray(X_test)
    w = decay ** np.arange(len(y_tr) - 1, -1, -1)
    y_pred: dict[str, np.ndarray] = {}
    iv: dict[str, np.ndarray] = {}
    notes: dict[str, str] = {}

    model = model_class(**params)
    model.fit(X_tr, y_tr)
    yhat = np.asarray(model.predict(X_te)).ravel()
    R_oof, mu_folds, fold_preds = core._oof_fold_predictions(
        model_class, params, X_tr, y_tr, X_te, n_folds, SEED
    )
    q, notes["NexCP-Split"] = core._cap_q(core.weighted_quantile(R_oof, w, 1 - alpha), R_oof)
    y_pred["NexCP-Split"], iv["NexCP-Split"] = yhat, np.c_[yhat - q, yhat + q]

    prev = core.RUN_NEXCP_FULL
    core.RUN_NEXCP_FULL = run_full
    try:
        lo, hi, notes["NexCP-Full"] = core._nexcp_full(
            model_class,
            params,
            X_tr,
            y_tr,
            X_te,
            yhat,
            w,
            alpha,
            half_range=2.0 * q,
            grid_size=full_grid_size,
            label=label,
        )
    finally:
        core.RUN_NEXCP_FULL = prev
    y_pred["NexCP-Full"], iv["NexCP-Full"] = yhat, np.c_[lo, hi]

    R_oob, mu_oob, bag_mean, has = core._jab_oob(
        model_class, params, X_tr, y_tr, X_te, n_bootstrap, SEED
    )
    lo, hi, n_cap = core._jackknife_plus(mu_oob, R_oob, w[has], alpha)
    notes["NexCP-J+aB"] = core._cap_count_note(n_cap, len(lo))
    y_pred["NexCP-J+aB"], iv["NexCP-J+aB"] = bag_mean, np.c_[lo, hi]

    lo, hi, n_cap = core._jackknife_plus(mu_folds, R_oof, w, alpha)
    notes["NexCP-CV+"] = core._cap_count_note(n_cap, len(lo))
    y_pred["NexCP-CV+"], iv["NexCP-CV+"] = np.mean(fold_preds, axis=0), np.c_[lo, hi]

    y = np.asarray(y_test, dtype=float).ravel()
    rows = []
    for s, name in NEXCP_NAMES.items():
        lo_, hi_ = iv[s][:, 0], iv[s][:, 1]
        cov = np.nan if np.all(np.isnan(lo_)) else float(np.mean((y >= lo_) & (y <= hi_)))
        wid = float(np.mean(hi_ - lo_))
        rmse = float(np.sqrt(np.mean((y - y_pred[s]) ** 2)))
        cwc = wid * (1 + np.exp(-50 * (cov - (1 - alpha))) if cov < (1 - alpha) else 1)
        rows.append([name, cov, wid, rmse, cwc])
    summary = pd.DataFrame(rows, columns=["Strategy", "Coverage", "Width", "RMSE", "CWC"])
    summary["Note"] = [notes.get(s, "") for s in NEXCP_NAMES]
    return StageResult(y_pred, iv, notes, summary, _values(y, y_pred, iv, list(NEXCP_NAMES)))


def online(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    alpha: float = 0.1,
    n_bootstrap: int = 30,
    strategies: list[str] | None = None,
) -> StageResult:
    """Online split / CV+ / J+aB, SAOCP, SF-OGD, FACI, ACI, MFCS (``conformal_predictions_online_super``)."""
    strategies = list(ONLINE_NAMES) if strategies is None else strategies
    np.random.seed(SEED)
    X_tr, y_tr = np.asarray(X_train), np.asarray(y_train).ravel()
    X_te, y_te = np.asarray(X_test), np.asarray(y_test, dtype=float).ravel()
    n_train, n_test = len(y_tr), len(y_te)

    base = model_class(**params)
    base.fit(X_tr, y_tr)
    yhat = np.asarray(base.predict(X_te)).ravel()
    res_te = np.abs(y_te - yhat)
    R_oof, mu_folds, _ = core._oof_fold_predictions(model_class, params, X_tr, y_tr, X_te, 5, SEED)

    y_pred: dict[str, np.ndarray] = {}
    iv: dict[str, np.ndarray] = {}
    notes: dict[str, str] = {}

    def band(name: str, centre: np.ndarray, q: Any) -> None:
        y_pred[name] = np.asarray(centre)
        iv[name] = np.c_[centre - q, centre + q]

    def jackknife_online(
        mu_rows: np.ndarray, R0: np.ndarray, centre: np.ndarray, res: np.ndarray
    ) -> tuple[np.ndarray, int]:
        lo, hi, n_cap = [], [], 0
        for j in range(n_test):
            mu = np.r_[mu_rows[:, j], np.full(j, centre[j])]
            R = np.r_[R0, res[:j]]
            lo_j, hi_j, c = core._jackknife_plus(mu[:, None], R, np.ones(len(R)), alpha)
            lo.append(lo_j[0])
            hi.append(hi_j[0])
            n_cap += c
        return np.c_[lo, hi], n_cap

    if "Online-Split" in strategies:
        q, notes["Online-Split"] = core._cap_q(
            core.weighted_quantile(R_oof, np.ones(n_train), 1 - alpha), R_oof
        )
        band("Online-Split", yhat, q)
    if "Online-CV+" in strategies:
        iv["Online-CV+"], n_cap = jackknife_online(mu_folds, R_oof, yhat, res_te)
        y_pred["Online-CV+"] = yhat
        notes["Online-CV+"] = core._cap_count_note(n_cap, n_test)
    if "Online-J+aB" in strategies:
        R_oob, mu_oob, bag_mean, _ = core._jab_oob(
            model_class, params, X_tr, y_tr, X_te, n_bootstrap, SEED
        )
        iv["Online-J+aB"], n_cap = jackknife_online(
            mu_oob, R_oob, bag_mean, np.abs(y_te - bag_mean)
        )
        y_pred["Online-J+aB"] = bag_mean
        notes["Online-J+aB"] = core._cap_count_note(n_cap, n_test)
    if "SAOCP" in strategies:
        band("SAOCP", yhat, core._saocp(R_oof, res_te, alpha))
    if "SF-OGD" in strategies:
        band("SF-OGD", yhat, core._sf_ogd(R_oof, res_te, alpha))
    if "FACI" in strategies:
        band("FACI", yhat, core._faci(R_oof, res_te, alpha))
    if "ACI" in strategies:
        q_seq, n_cap = core._aci(R_oof, res_te, alpha, gamma=0.005)
        band("ACI", yhat, q_seq)
        notes["ACI"] = (
            ""
            if n_cap == 0
            else (
                f"{n_cap} of {n_test} steps had alpha_t <= 0 (infinite ACI set, capped at the largest error)"
            )
        )
    if "MFCS-Split" in strategies:
        q, notes["MFCS-Split"] = core._cap_q(
            core.weighted_quantile(R_oof, np.ones(n_train), 1 - alpha), R_oof
        )
        band("MFCS-Split", yhat, q)
    if "MFCS-Full" in strategies:
        lo, hi, preds, n_cap = [], [], [], 0
        for j in range(n_test):
            X_h, y_h = np.vstack([X_tr, X_te[:j]]), np.r_[y_tr, y_te[:j]]
            m = model_class(**params)
            m.fit(X_h, y_h)
            p = float(np.asarray(m.predict(X_te[j : j + 1])).ravel()[0])
            R_h, _, _ = core._oof_fold_predictions(
                model_class, params, X_h, y_h, X_te[j : j + 1], 5, SEED
            )
            q = core.weighted_quantile(R_h, np.ones(len(R_h)), 1 - alpha)
            if not np.isfinite(q):
                q, n_cap = float(np.max(R_h)), n_cap + 1
            preds.append(p)
            lo.append(p - q)
            hi.append(p + q)
        y_pred["MFCS-Full"], iv["MFCS-Full"] = np.asarray(preds), np.c_[lo, hi]
        notes["MFCS-Full"] = core._cap_count_note(n_cap, n_test)

    rows = []
    for s in y_pred:
        lo_, hi_ = iv[s][:, 0], iv[s][:, 1]
        cov = float(np.mean((y_te >= lo_) & (y_te <= hi_)))
        wid = float(np.mean(hi_ - lo_))
        rmse = float(np.sqrt(np.mean((y_te - y_pred[s]) ** 2)))
        rows.append([ONLINE_NAMES[s], cov, wid, rmse, wid * (1 + (cov < (1 - alpha)) * (1 - cov))])
    summary = pd.DataFrame(rows, columns=["Strategy", "Coverage", "Width", "RMSE", "CWC"])
    summary["Note"] = [notes.get(s, "") for s in y_pred]
    return StageResult(y_pred, iv, notes, summary, _values(y_te, y_pred, iv, list(y_pred)))


def cop(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    alpha: float = 0.1,
    lr: float = 0.05,
    T_burnin: int | None = None,
    scale: float = 0.5,
    random_state: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conformal Optimistic Prediction (``conformal_predictions_COP``); returns (summary, values).

    ``T_burnin`` defaults to the notebooks' FIX D5 value ``min(50, n_test // 2)``.
    """
    np.random.seed(random_state)
    y_true = np.asarray(y_test, dtype=float).ravel()
    if T_burnin is None:
        T_burnin = min(50, len(y_true) // 2)
    model = model_class(**params)
    model.fit(X_train, y_train)
    y_pred = np.asarray(model.predict(X_test)).ravel()
    scores = np.abs(y_true - y_pred)
    T = len(scores)
    R_oof, _, _ = core._oof_fold_predictions(
        model_class,
        params,
        np.asarray(X_train),
        np.asarray(y_train).ravel(),
        np.asarray(X_test)[:1],
        5,
        123,
    )
    init_q = np.quantile(R_oof, 1 - alpha)
    qs, qts, integ, covered = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    qs[0] = qts[0] = init_q
    for t in range(T - 1):
        covered[t] = 1 if qs[t] >= scores[t] else 0
        hist = np.r_[R_oof, scores[: t + 1]][-T_burnin:]
        lr_t = lr * (np.max(hist) - np.min(hist))
        grad = alpha if covered[t] else -(1 - alpha)
        if t < T_burnin:
            grad_i = 0.0
        else:
            window = scores[t - T_burnin : t]
            grad_i = np.mean(window <= qts[t] - lr_t * grad) - (1 - alpha)
        qts[t + 1] = qts[t] - lr_t * grad
        integ[t + 1] = lr_t * (-scale * grad_i)
        qs[t + 1] = max(0, qts[t + 1] + integ[t + 1])
    covered[-1] = 1 if qs[-1] >= scores[-1] else 0
    ymin, ymax = y_pred - qs, y_pred + qs
    summary = pd.DataFrame(
        [
            {
                "Strategy": "COP",
                "Coverage": float(np.mean(covered)),
                "Width": float(np.mean(ymax - ymin)),
                "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
                "Alpha": alpha,
                "LR": lr,
                "Scale": scale,
            }
        ]
    )
    values = pd.DataFrame(
        {
            "sample_index": np.arange(T),
            "y_true": y_true,
            "y_pred": y_pred,
            "ymin": ymin,
            "ymax": ymax,
            "width": ymax - ymin,
            "is_covered": covered.astype(int),
            "score_residual": scores,
            "adaptive_q": qs,
        }
    )
    return summary, values


def extreme(
    model_class: Any,
    params: dict,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    alpha: float = 0.1,
    calib_size: float = 0.3,
    random_state: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One-sided Extreme CP (``conformal_predictions_EXTREME``); returns (summary, values, GPD table).

    The notebooks call it with ``calib_size=0.3``.
    """
    from sklearn.model_selection import train_test_split

    np.random.seed(random_state)
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=calib_size, random_state=random_state, shuffle=True
    )
    model = model_class(**params)
    model.fit(X_fit, y_fit)
    y_pred = np.asarray(model.predict(X_test)).ravel()
    scores = np.asarray(y_cal).ravel() - np.asarray(model.predict(X_cal)).ravel()
    q, table = core._conformalize_gpd_max(scores, 1 - alpha, min_obs_gpd=10)
    note = ""
    if not np.isfinite(q):
        q = core.weighted_quantile(scores, np.ones(len(scores)), 1 - alpha)
        note = "GPD fit failed at every threshold; empirical conformal quantile used"
    best = table.loc[table["q_threshold"].idxmax()] if table["q_threshold"].notna().any() else None
    u = float(best["threshold_u"]) if best is not None else np.nan
    n_exc = int(best["n_exceedances"]) if best is not None else 0
    y_true = np.asarray(y_test, dtype=float).ravel()
    ymax = y_pred + q
    summary = pd.DataFrame(
        [
            {
                "Strategy": "EXTREME CP",
                "Coverage": float(np.mean(y_true <= ymax)),
                "Width": q,
                "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
                "q_extreme": q,
                "threshold_u": u,
                "n_exceedances": n_exc,
                "Note": note,
            }
        ]
    )
    values = pd.DataFrame(
        {
            "sample_index": np.arange(len(y_true)),
            "y_true": y_true,
            "y_pred": y_pred,
            "ymin": np.array([None] * len(y_true), dtype=object),
            "ymax": ymax,
            "width": np.full(len(y_true), q),
            "is_covered": (y_true <= ymax).astype(int),
            "residual": y_true - y_pred,
        }
    )
    return summary, values, table
