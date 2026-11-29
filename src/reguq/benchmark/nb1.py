"""Notebook 1 (Optuna AutoSampler hyper-parameter tuning) as a library stage.

Runs the notebook's own cells (``_nb1_core``, verbatim) on a dataset folder and writes what the
notebook writes, into ``out``:

* ``test.xlsx``: ``RMSE_Trials_<model>`` sheets (with plots), ``Predictions``, ``Tuning_Time`` and
  ``Pruning_Summary``.
* ``best_params.pkl`` / ``best_params.json``: the tuning results the other notebooks load.
* ``test_results.xlsx``: ``data`` and the per-model plot sheets (``get_best_models_and_predict``),
  plus the best-score plots (``plot_best_scores``) and, with ``explain=True``, the InterpretML
  explanations (``generate_interpretml_explanations_summary_pruners``).
* ``models/``: the best model of every (model, pruner) pair, as the notebook saves them.

The search is the notebook's: 10 models x 8 pruners x 50 trials, 5-fold CV on the training data,
``AutoSampler(seed=42)`` (vendored, exact version). On Kaggle's CPU it took about 100 minutes.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .data import BenchmarkData


@contextlib.contextmanager
def _cwd(path: Path) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def run(
    data: BenchmarkData, out: str | Path, target_label: str | None = None, explain: bool = False
) -> dict[tuple[str, str], Any]:
    """Tune every notebook model on ``data`` and write notebook 1's outputs into ``out``.

    Returns ``best_scores_autosampler`` (``{(model, pruner): {...}}``), the object the notebook
    pickles to ``best_params.pkl``.
    """
    from . import _nb1_core as core

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    core.MODEL_SAVE_DIR = str(out / "models")
    core.OUTPUT_DIR = str(out)
    core.TARGET_LABEL = target_label or data.target_name
    core.feature_names = list(data.feature_names)

    # the notebook's temporary plot files go to the working directory: keep them inside ``out``
    with _cwd(out):
        best = core.hyperparameter_tuning_all(
            data.X_train, data.y_train, data.X_test, data.y_test, str(out / "test.xlsx")
        )
        with open(out / "best_params.pkl", "wb") as f:
            pickle.dump(best, f)
        with open(out / "best_params.json", "w") as f:
            json.dump({f"{m} | {p}": v for (m, p), v in best.items()}, f, indent=1, default=str)
        # notebook cell 19 names its workbook after the test file: test.csv -> test_results.xlsx
        core.get_best_models_and_predict(
            best, data.X_train, data.y_train, data.X_test, data.y_test, str(out / "test.csv")
        )
        core.plot_best_scores(best, str(out / "test_results.xlsx"))
        if explain:
            core.generate_interpretml_explanations_summary_pruners(
                best,
                data.X_train,
                data.y_train,
                data.X_test_raw,
                core.feature_names,
                excel_file_path=str(out / "test_results.xlsx"),
            )
    return best
