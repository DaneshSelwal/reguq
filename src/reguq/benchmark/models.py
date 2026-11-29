"""The regressors of the benchmark notebooks, constructed exactly as the notebooks do.

Model names follow the notebook cells: ``LightGBM``, ``XGBoost``, ``GPBoost``,
``NGBoost``, ``GradientBoosting``, ``CatBoost``, ``HGBR`` (note: the notebooks'
``HistGradientBoostingRegressor`` is ``pgbm.sklearn``'s probabilistic version,
not scikit-learn's), ``PGBM`` and ``TabNet``.

Excel file names per model follow the notebooks (``Gradient Boosting.xlsx``,
``HGBM.xlsx``, ...): see :data:`EXCEL_NAME`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin

MODELS = [
    "LightGBM",
    "XGBoost",
    "GPBoost",
    "NGBoost",
    "GradientBoosting",
    "CatBoost",
    "HGBR",
    "PGBM",
    "TabNet",
]

EXCEL_NAME = {
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "GPBoost": "GPBoost",
    "NGBoost": "NGBoost",
    "GradientBoosting": "Gradient Boosting",
    "CatBoost": "CatBoost",
    "HGBR": "HGBM",
    "PGBM": "PGBM",
    "TabNet": "TabNet",
}


def _mse_objective(yhat: Any, y: Any, sample_weight: Any = None) -> Any:
    import torch

    yhat = yhat if torch.is_tensor(yhat) else torch.from_numpy(np.array(yhat)).float()
    y = y if torch.is_tensor(y) else torch.from_numpy(np.array(y)).float()
    return yhat - y, torch.ones_like(yhat)


def _rmse_metric(yhat: Any, y: Any, sample_weight: Any = None) -> Any:
    import torch

    yhat = yhat if torch.is_tensor(yhat) else torch.from_numpy(np.array(yhat)).float()
    y = y if torch.is_tensor(y) else torch.from_numpy(np.array(y)).float()
    return torch.sqrt(torch.mean((yhat - y) ** 2))


class PGBMWrapper(BaseEstimator, RegressorMixin):
    """The notebooks' ``PGBMWrapper`` (torch PGBM with an MSE objective), clone-safe (FIX M6)."""

    def __init__(self, **params: Any) -> None:
        self.params = params

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return dict(self.params)

    def set_params(self, **params: Any) -> PGBMWrapper:
        self.params.update(params)
        return self

    def fit(self, X: Any, y: Any) -> PGBMWrapper:
        from pgbm.torch import PGBM

        p = {k: v for k, v in self.params.items() if k not in ("Dist", "Score")}
        self.model = PGBM()
        self.model.train(
            train_set=(np.asarray(X), np.asarray(y)),
            objective=_mse_objective,
            metric=_rmse_metric,
            params=p,
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(np.asarray(X)).numpy()


def model_class(name: str) -> Any:
    """Return the estimator class the notebooks use for ``name``."""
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
        from pgbm.sklearn import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor
    if name == "PGBM":
        return PGBMWrapper
    if name == "TabNet":
        return tabnet_cp_class()
    raise KeyError(f"unknown notebook model {name!r}; known: {MODELS}")


def make(name: str, params: dict[str, Any]) -> Any:
    return model_class(name)(**params)


class NotebookQuantileModel(BaseEstimator, RegressorMixin):
    """Quantile model at level ``q``, built the way notebook 5 (FIX M1) builds it.

    native quantile loss    LightGBM, GPBoost, XGBoost, sklearn GradientBoosting, CatBoost, TabNet
    predictive distribution NGBoost (ppf), PGBM (sampled forecasts), pgbm HGBR (mean, std)
    """

    def __init__(self, model_class: Any, params: dict[str, Any] | None, q: float) -> None:
        self.model_class = model_class
        self.params = params
        self.q = q

    def _kind(self) -> str:
        return str(self.model_class.__name__)

    def fit(self, X: Any, y: Any) -> NotebookQuantileModel:
        p, q, name = dict(self.params or {}), self.q, self._kind()
        X_, y_ = np.asarray(X), np.asarray(y).ravel()
        if name in ("LGBMRegressor", "GPBoostRegressor"):
            p.update(objective="quantile", alpha=q)
        elif name == "XGBRegressor":
            p.update(objective="reg:quantileerror", quantile_alpha=q)
        elif name == "GradientBoostingRegressor":
            p.update(loss="quantile", alpha=q)
        elif name == "CatBoostRegressor":
            p.pop("objective", None)
            p.update(loss_function=f"Quantile:alpha={q}")
        if "TabNet" in name:
            import torch

            def _pinball(y_pred: Any, y_true: Any) -> Any:
                e = y_true - y_pred
                return torch.mean(torch.maximum(q * e, (q - 1) * e))

            self.model_ = self.model_class(**p)
            self.model_.fit(X_, y_, loss_fn=_pinball)
        else:
            self.model_ = self.model_class(**p)
            self.model_.fit(X_, y_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_, q, name = np.asarray(X), self.q, self._kind()
        if name == "NGBRegressor":
            return np.asarray(self.model_.pred_dist(X_).ppf(q)).ravel()
        if name == "PGBMWrapper":
            s = self.model_.model.predict_dist(X_)
            s = s.cpu().numpy() if hasattr(s, "cpu") else np.asarray(s)
            return np.quantile(s, q, axis=0).ravel()
        if name == "HistGradientBoostingRegressor":
            mu, sd = self.model_.predict(X_, return_std=True)
            return (np.asarray(mu) + np.asarray(sd) * norm.ppf(q)).ravel()
        return np.asarray(self.model_.predict(X_)).ravel()


def tabnet_cp_class() -> Any:
    """Notebook 5's ``TabNetRegressorCP``: TabNet with 1-D ``y`` in and 1-D predictions out."""
    from pytorch_tabnet import TabNetRegressor

    class TabNetRegressorCP(TabNetRegressor):
        def fit(self, X: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
            y_ = np.array(y)
            if y_.ndim == 1:
                y_ = y_.reshape(-1, 1)
            return super().fit(X, y_, *args, **kwargs)

        def predict(self, X: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            return super().predict(X, *args, **kwargs).flatten()

    TabNetRegressorCP.__module__ = __name__
    return TabNetRegressorCP
