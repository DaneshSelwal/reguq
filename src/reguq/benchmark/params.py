"""Tuned parameters written by notebook 1 (``best_params.pkl`` / ``best_params.json``)."""

from __future__ import annotations

import importlib
import json
import pickle
import re
from pathlib import Path
from typing import Any

# Name used in a notebook cell -> model name stored by the tuning notebook.
NOTEBOOK_KEYS = {
    "RandomForest": "Random Forest",
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "GPBoost": "GPBoost",
    "NGBoost": "NGBoost",
    "GradientBoosting": "Gradient Boosting",
    "HGBR": "HistGradientBoosting",
    "HistGradientBoosting": "HistGradientBoosting",
    "CatBoost": "CatBoost",
    "TabNet": "TabNet",
    "PGBM": "PGBM",
}


def load_tuning_results(path: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load the tuning results keyed by ``(model, pruner)``.

    The pickle stores tuple keys; the JSON copy stores ``"model | pruner"``.
    """
    path = Path(path)
    if path.suffix == ".pkl":
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
        return {tuple(k): v for k, v in raw.items()}
    raw = json.loads(path.read_text())
    out = {tuple(k.split(" | ", 1)): v for k, v in raw.items()}
    for (
        v
    ) in out.values():  # the JSON copy writes classes (NGBoost Dist / Score) as "<class 'a.b.C'>"
        bp = v.get("best_params", {})
        for name, val in list(bp.items()):
            bp[name] = _class_from_repr(val)
    return out


def _class_from_repr(val: Any) -> Any:
    m = re.fullmatch(r"<class '([\w.]+)'>", val) if isinstance(val, str) else None
    if m is None:
        return val
    mod, _, cls = m.group(1).rpartition(".")
    try:
        return getattr(importlib.import_module(mod), cls)
    except (ImportError, AttributeError):
        return val  # backend not installed; the caller that needs it will fail clearly


def best_params(results: dict[tuple[str, str], dict[str, Any]], model: str) -> dict[str, Any]:
    """The notebooks' ``get_best_model_params``: the pruner with the lowest ``best_score``."""
    if model not in NOTEBOOK_KEYS:
        raise KeyError(f"unknown model {model!r}; known: {sorted(NOTEBOOK_KEYS)}")
    key = NOTEBOOK_KEYS[model]
    entries = {k: v for k, v in results.items() if k[0] == key}
    if not entries:
        raise KeyError(f"no tuning results for {key!r}")
    return dict(min(entries.values(), key=lambda v: v["best_score"])["best_params"])
