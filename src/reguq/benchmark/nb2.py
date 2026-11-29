"""Notebook 2 (Quantile Regression), v2.0.

One quantile model per level for each tuned regressor, monotone rearrangement
(FIX Q2), and the notebook's metrics: crossing rate, average interval length at
60/80/90% coverage, Gaussian NLL from the 5%/50%/95% quantiles, and the
weighted quantile CRPS (FIX Q4).

The quantile models are built the way each notebook cell builds them (same
parameter overrides and seeds), so with the same tuned parameters the
predictions are identical to the notebook's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..metrics.distributional import crps_quantile
from ..quantile.multi import crossing_rate, rearrange_quantiles
from .data import BenchmarkData
from .models import model_class

QUANTILES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
COVERAGE_LEVELS = [0.6, 0.8, 0.9]


def _per_level_params(name: str, params: dict[str, Any], q: float) -> dict[str, Any]:
    """The parameter overrides each notebook-2 cell applies for quantile level ``q``."""
    p = dict(params)
    if name == "LightGBM":
        p.update(objective="quantile", alpha=q, random_state=42)
    elif name == "XGBoost":
        p.update(objective="reg:quantileerror", quantile_alpha=q, random_state=42)
    elif name == "GPBoost":
        for k in ("objective", "alpha", "quantile_alpha", "boosting_type", "metric", "eval_metric"):
            p.pop(k, None)
        p.update(objective="quantile", alpha=q, random_state=42)
    elif name == "GradientBoosting":
        p.update(loss="quantile", alpha=q, random_state=42)
    elif name == "CatBoost":
        for k in ("objective", "loss_function", "eval_metric"):
            p.pop(k, None)
        p.update(loss_function=f"Quantile:alpha={q}", random_seed=42)
    elif name == "HGBR":
        p.update(loss="quantile", quantile=q, random_state=42)
    else:
        raise KeyError(name)
    return p


def quantile_predictions(
    name: str, params: dict[str, Any], data: BenchmarkData, quantiles: list[float] = QUANTILES
) -> pd.DataFrame:
    """Raw (unsorted) quantile predictions on the test set, columns ``quantiles + ['Actual']``."""
    out = pd.DataFrame()
    if name == "NGBoost":
        from ngboost.distns import Normal
        from ngboost.scores import LogScore

        p = {k: v for k, v in params.items() if k not in ("Score", "Dist")}
        p.update(Dist=Normal, Score=LogScore, random_state=42, verbose=False)
        dist = model_class("NGBoost")(**p).fit(data.X_train, data.y_train).pred_dist(data.X_test)
        for q in quantiles:
            out[q] = dist.loc + norm.ppf(q) * dist.scale
    elif name == "PGBM":
        from .models import PGBMWrapper

        m = PGBMWrapper(**params).fit(data.X_train, np.asarray(data.y_train))
        s = m.model.predict_dist(np.asarray(data.X_test))
        s = s.cpu().numpy() if hasattr(s, "cpu") else np.asarray(s)
        for q in quantiles:
            out[q] = np.quantile(s, q, axis=0)
    elif name == "TabNet":
        out = _tabnet_quantiles(params, data, quantiles)
    else:
        cls = model_class(name)
        for q in quantiles:
            m = cls(**_per_level_params(name, params, q))
            if name == "CatBoost":
                m.fit(data.X_train, data.y_train, verbose=0)
            else:
                m.fit(data.X_train, data.y_train)
            out[q] = m.predict(data.X_test)
    out["Actual"] = np.asarray(data.y_test).ravel()
    return out


def _tabnet_quantiles(
    params: dict[str, Any], data: BenchmarkData, quantiles: list[float]
) -> pd.DataFrame:
    """Notebook 2's TabNet cell (cell 73): one TabNet per quantile, trained with the pinball loss.

    Early stopping uses a 20 % validation split of the training data (``random_state=42``), scored
    with the pinball loss of the quantile being trained; the fit arguments are the notebook's.
    """
    import torch
    from pytorch_tabnet import TabNetRegressor
    from pytorch_tabnet.metrics import Metric
    from sklearn.model_selection import train_test_split

    X_train_np = np.array(data.X_train)
    y_train_np = np.array(data.y_train).reshape(-1, 1)
    X_test_np = np.array(data.X_test)

    def quantile_loss(q: float) -> Any:
        def loss(y_pred: Any, y_true: Any) -> Any:
            error = y_true - y_pred
            return torch.mean(torch.maximum(q * error, (q - 1) * error))

        return loss

    X_fit_np, X_val_np, y_fit_np, y_val_np = train_test_split(
        X_train_np, y_train_np, test_size=0.2, random_state=42
    )

    def pinball_metric(q: float) -> Any:
        class Pinball(Metric):  # type: ignore[misc]
            def __init__(self) -> None:
                self._name = f"pinball_{q}"
                self._maximize = False

            def __call__(self, y_true: Any, y_score: Any, weights: Any = None) -> float:
                e = np.asarray(y_true, dtype=float) - np.asarray(y_score, dtype=float)
                return float(np.mean(np.maximum(q * e, (q - 1) * e)))

        return Pinball

    out = pd.DataFrame()
    for q in quantiles:
        model = TabNetRegressor(**params)
        model.fit(
            X_fit_np,
            y_fit_np,
            eval_set=[(X_val_np, y_val_np)],
            eval_metric=[pinball_metric(q)],
            loss_fn=quantile_loss(q),
            max_epochs=200,
            patience=30,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False,
        )
        out[q] = model.predict(X_test_np).ravel()
    return out


@dataclass
class QuantileEvaluation:
    rows: int
    rows_crossing: int
    pct_crossing: float
    intervals: list[
        tuple[float, float, float, float]
    ]  # (coverage level, lower q, upper q, mean length)
    nll: np.ndarray
    crps: np.ndarray
    coverage90: float
    empirical_quantiles: list[float] = field(default_factory=list)

    @property
    def average_nll(self) -> float:
        return float(self.nll.mean())

    @property
    def average_crps(self) -> float:
        return float(self.crps.mean())


def evaluate(pred: pd.DataFrame, quantiles: list[float] = QUANTILES) -> QuantileEvaluation:
    """The metrics of ``evaluate_uncertainity_matrix`` and ``quantile_regression_print``."""
    raw = pred[quantiles].to_numpy(float)
    crossed = (np.diff(raw, axis=1) < 0).any(axis=1)
    q = rearrange_quantiles(raw)
    df = pd.DataFrame(q, columns=quantiles)
    y = pred["Actual"].to_numpy(float)

    intervals = []
    for c in COVERAGE_LEVELS:
        lo_t = (1 - c) / 2
        lo = min(quantiles, key=lambda x: abs(x - lo_t))
        hi = min(quantiles, key=lambda x: abs(x - (1 - lo_t)))
        intervals.append((c, lo, hi, float((df[hi] - df[lo]).mean())))

    z = norm.ppf(0.95) - norm.ppf(0.05)
    sd = np.clip((df[0.95] - df[0.05]).to_numpy() / z, 1e-6, None)
    nll = -norm.logpdf(y, loc=df[0.5].to_numpy(), scale=sd)
    crps = np.asarray(crps_quantile(y, q, quantiles, reduction="none"))
    cov = float(np.mean((y >= df[0.05]) & (y <= df[0.95])))
    emp = [float((df[t] >= y).mean()) for t in quantiles]
    assert abs(crossing_rate(raw) - crossed.mean()) < 1e-12
    return QuantileEvaluation(
        len(y), int(crossed.sum()), round(100.0 * crossed.mean(), 2), intervals, nll, crps, cov, emp
    )


def values_sheet_rows(ev: QuantileEvaluation) -> list[list[Any]]:
    """Rows of the notebook's ``Values`` sheet, in the same order and format."""
    rows: list[list[Any]] = [
        [
            "Rows with quantile crossing (before sorting)",
            ev.rows_crossing,
            "of",
            ev.rows,
            "rows",
            f"{ev.pct_crossing}%",
        ]
    ]
    for c, lo, hi, length in ev.intervals:
        rows.append(
            [
                f"Coverage level: {c * 100:.0f}%",
                f"Interval: [{lo}, {hi}]",
                f"Average Interval Length: {length:.4f}",
            ]
        )
    rows.append(["Average Negative Log-Likelihood (NLL)", ev.average_nll])
    rows.append(["NLL Values"])
    rows += [[float(v)] for v in ev.nll]
    rows.append(["Average Continuous Ranked Probability Score (CRPS)", ev.average_crps])
    rows.append(["CRPS Values"])
    rows += [[float(v)] for v in ev.crps]
    return rows
