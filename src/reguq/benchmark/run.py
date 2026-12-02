"""Run the v2.0 benchmark notebooks with reguq and write the same workbooks.

``python -m reguq.benchmark DATA_DIR OUT_DIR [--stages nb2,nb5,...] [--models LightGBM,...]``

``DATA_DIR`` holds ``train.csv``, ``test.csv`` (target in the last column) and
``best_params.pkl`` or ``best_params.json`` (notebook 1's tuning results).
``OUT_DIR`` receives one folder per notebook, named as in the benchmark repo,
with one workbook per model named as the notebooks name them.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import _port
from .data import BenchmarkData, load_dataset
from .models import EXCEL_NAME, model_class
from .params import best_params, load_tuning_results

log = logging.getLogger(__name__)

CORE_MODELS = ["LightGBM", "XGBoost", "GPBoost", "NGBoost", "GradientBoosting", "CatBoost", "HGBR"]
FOLDERS = {
    "nb1": "hyperparameter_tuning",
    "nb2": "quantile_regression",
    "nb3": "probabilistic_distribution",
    "nb4": "probabilistic_distribution_card",
    "nb5": "conformal_predictions_mapie_puncc",
    "nb6": "conformal_predictions_nexcp_adaptivecp_mfcs",
    "nb7": "conformal_predictions_adaptive_coverage_policies",
    "nb8": "hyperspherical_confidence_mapping_hcm",
}
ALPHA = 0.1


def _xlsx(folder: Path, model: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder / f"{EXCEL_NAME.get(model, model)}.xlsx")


# ---------------------------------------------------------------- stages
def stage_nb2(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import _nb2_core as core
    from . import nb2

    _port.configure(core, len(data.y_test), label)
    core.feature_names = list(data.feature_names)
    for m in models:
        pred = nb2.quantile_predictions(m, best_params(tuning, m), data)
        path = _xlsx(out, m)
        core.quantile_regression_print(pred, path)
        raw = (
            data.X_test_raw if data.X_test_raw is not None else data.X_test
        )  # notebook: unscaled x_test
        core.evaluation_features_print(pred, raw.copy(), path)
        core.evaluate_uncertainity_matrix(pred, nb2.QUANTILES, path, model_name=m)
        core.calibrate_and_plot_intervals(pred, path)
        core.plot_quantile_intervals_to_excel(pred, path)


def stage_nb3(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import nb3

    runs: dict[str, Any] = {}
    jobs: list[tuple[str, Callable[[], Any]]] = []
    if "NGBoost" in models:
        jobs.append(
            ("NGBoost", lambda: nb3.ngboost_distribution(best_params(tuning, "NGBoost"), data))
        )
    if "PGBM" in models:
        jobs.append(("PGBM", lambda: nb3.pgbm_distribution(best_params(tuning, "PGBM"), data)))
    for m in ("GPBoost", "GradientBoosting", "CatBoost", "XGBoost", "LightGBM"):
        if m in models:
            jobs.append(
                (
                    f"{m}_TF",
                    partial(nb3.treeffuser_distribution, m, best_params(tuning, m), data),
                )
            )
    for m in ("LightGBM", "XGBoost"):
        if m in models:
            jobs.append(
                (f"{m}_IBUG", partial(nb3.ibug_distribution, m, best_params(tuning, m), data))
            )
    for key, job in jobs:
        try:
            runs[key] = job()
        except ImportError as e:  # treeffuser / ibug / pgbm are optional
            log.warning("nb3 %s skipped: %s", key, e)
            continue
        nb3.write_workbook(runs[key], data, key, str(out), label)
    order = {
        "NGBoost": "NGBoost",
        "PGBM": "PGBM",
        "LightGBM_IBUG": "LGBM",
        "XGBoost_IBUG": "XGBoost",
        "LightGBM_TF": "LightGBM_TF",
        "XGBoost_TF": "XGBoost_TF",
        "CatBoost_TF": "CatBoost_TF",
        "GPBoost_TF": "GPBoost_TF",
        "GradientBoosting_TF": "GradientBoosting_TF",
    }
    if runs:
        nb3.matrix_evaluation(
            {order[k]: runs[k] for k in order if k in runs},
            data,
            str(out / "Matrix Evaluation.xlsx"),
        )


def stage_nb4(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import nb4

    runs = {}
    for m in models:
        runs[m] = nb4.card_distribution(m, best_params(tuning, m), data)
        nb4.write_workbook(runs[m], data, m, str(out), label)
    nb4.matrix_evaluation(runs, data, str(out / "Matrix Evaluation.xlsx"))


def stage_nb5(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import nb5_workbook

    for m in models:
        nb5_workbook.write(m, model_class(m), best_params(tuning, m), data, _xlsx(out, m), label)


def stage_nb6(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import _nb6_notebook as nbk

    _port.configure(nbk, len(data.y_test), label)
    ant: Any
    try:
        from . import _nb6_alphanet as ant

        _port.configure(ant, len(data.y_test), label)
    except ImportError as e:
        ant = None
        log.warning("nb6 AlphaNet skipped (needs torch): %s", e)
    for m in models:
        if m in ("PGBM", "TabNet"):
            _stage_nb6_section(m, data, tuning, _xlsx(out, m), label)
            continue
        cls, p, path = model_class(m), best_params(tuning, m), _xlsx(out, m)
        common = dict(
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            model_name=m,
            excel_file_path=path,
            alpha=ALPHA,
        )
        nbk.conformal_predictions_NEXCP(model_class=cls, best_params=p, **common)
        nbk.conformal_predictions_online_super(model_class=cls, model_params=p, **common)
        nbk.conformal_predictions_COP(
            model_class=cls, model_params=p, T_burnin=data.cop_burnin, **common
        )
        nbk.conformal_predictions_EXTREME(model_class=cls, model_params=p, calib_size=0.3, **common)
        if ant is not None:
            ant.conformal_predictions_AlphaNet(model_class=cls, model_params=p, **common)


def _stage_nb6_section(m: str, data: BenchmarkData, tuning: dict, path: str, label: str) -> None:
    """Notebook 6's own PGBM (cells 73-81) and TabNet (cells 83-90) sections, as the notebook calls them."""
    import numpy as np
    import pandas as pd

    # cell 74: the notebook converts the data to arrays before the PGBM section; TabNet runs after it
    X_tr, y_tr = np.array(data.X_train), np.array(data.y_train)
    X_te, y_te = np.array(data.X_test), np.array(data.y_test)
    p = dict(best_params(tuning, m))
    if m == "PGBM":
        from . import _nb6_pgbm as pg

        _port.configure(pg, len(data.y_test), label)
        for key in ("Dist", "Score"):  # cell 74
            p.pop(key, None)
        args = dict(
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            model_name="PGBM",
            excel_file_path=path,
            alpha=ALPHA,
        )
        pg.conformal_predictions_NEXCP_PGBM(model_class=pg.PGBMWrapper, best_params=p, **args)
        pg.conformal_predictions_online_super_PGBM(
            model_class=pg.PGBMWrapper, model_params=p, strategies="all", **args
        )
        pg.conformal_predictions_COP_PGBM(model_class=pg.PGBMWrapper, model_params=p, **args)
        pg.conformal_predictions_EXTREME_PGBM(
            model_class=pg.PGBMWrapper, model_params=p, calib_size=0.3, **args
        )
        pg.conformal_predictions_AlphaNet_PGBM(model_class=pg.PGBMWrapper, model_params=p, **args)
        return

    from . import _nb6_notebook as nbk
    from . import _nb6_tabnet as tb

    _port.configure(tb, len(data.y_test), label)
    tb.conformal_predictions_NEXCP_tabnet(  # cell 85
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        best_params=p,
        model_name="TabNet",
        excel_file_path=path,
        alpha=ALPHA,
        decay=0.99,
        n_folds=5,
        n_bootstrap=50,
    )
    y_tr_s, y_te_s = pd.Series(y_tr), pd.Series(y_te)  # cell 86
    args = dict(
        model_class=tb.TabNetRegressorCP,
        model_params=p,
        X_train=X_tr,
        y_train=y_tr_s,
        X_test=X_te,
        y_test=y_te_s,
        model_name="TabNet",
        excel_file_path=path,
        alpha=ALPHA,
    )
    nbk.conformal_predictions_online_super(  # cell 86
        **args,
        strategies="all",
        window_min=50,
        window_max=500,
        window_grid=(25, 50, 100, 200, 400),
        n_bootstrap=30,
    )
    nbk.conformal_predictions_COP(  # cell 87
        **args, lr=0.05, T_burnin=data.cop_burnin, scale=0.5
    )
    nbk.conformal_predictions_EXTREME(  # cell 88
        **args, calib_size=0.4, gpd_threshold_quantile=0.95, n_bootstrap=30
    )
    tb.conformal_predictions_AlphaNet_tabnet(  # cell 90
        X_train=X_tr,
        y_train=y_tr_s,
        X_test=X_te,
        y_test=y_te_s,
        best_params=p,
        model_name="TabNet",
        excel_file_path=path,
        alpha=ALPHA,
    )


def stage_nb7(
    data: BenchmarkData, tuning: dict, out: Path, models: Iterable[str], label: str
) -> None:
    from . import _nb7_core as core

    _port.configure(core, len(data.y_test), label)
    for m in models:
        core.run_full_acp_pipeline(
            model_class(m),
            best_params(tuning, m),
            data.X_train,
            data.y_train,
            data.X_test,
            data.y_test,
            m,
            _xlsx(out, m),
        )


def stage_nb8(data_dir: Path, out: Path, label: str) -> None:
    from . import nb8

    nb8.run(data_dir, out, target_label=label)


STAGES = [
    "nb2",
    "nb3",
    "nb4",
    "nb5",
    "nb6",
    "nb7",
    "nb8",
]  # nb1 (tuning, ~100 min) runs only when asked
ALL_STAGES = ["nb1", *STAGES]


def run(
    data_dir: str | Path,
    out_dir: str | Path,
    stages: Iterable[str] = STAGES,
    models: Iterable[str] = CORE_MODELS,
    target_label: str | None = None,
    tuning_file: str | Path | None = None,
    isolate: bool = True,
) -> Path:
    """Run ``stages`` for ``models`` on ``data_dir``; returns ``out_dir``.

    With ``isolate=True`` (the default) every stage runs in its own fresh Python
    process, as every notebook runs in its own kernel. Run in one process, a stage can change
    process-wide state (thread pools, library settings) that a later stage's long torch training
    (CARD, TabNet) picks up, which changed notebook 4's results when it ran after notebook 3.
    ``tuning_file`` overrides the ``best_params.pkl``/``.json`` looked up in ``data_dir``.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    data = load_dataset(data_dir)
    label = target_label or data.target_name
    models = list(models)
    stages = list(stages)
    unknown = [st for st in stages if st not in FOLDERS]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; known: {ALL_STAGES}")
    if "nb1" in stages:  # tune first; the later stages use these results, as in the notebooks
        t0 = time.time()
        from . import nb1

        tuning = nb1.run(
            data, out_dir / FOLDERS["nb1"], target_label=label, test_csv=data_dir / "test.csv"
        )
        log.info("nb1 done in %.0f s -> %s", time.time() - t0, out_dir / FOLDERS["nb1"])
        stages = [st for st in stages if st != "nb1"]
        tuning_file = out_dir / FOLDERS["nb1"] / "best_params.pkl"
    elif tuning_file is not None:
        tuning_file = Path(tuning_file)
        tuning = load_tuning_results(tuning_file)
    else:
        tuning_file = next(
            (
                data_dir / f
                for f in ("best_params.pkl", "best_params.json")
                if (data_dir / f).exists()
            ),
            None,
        )
        if tuning_file is None:
            raise FileNotFoundError(
                f"no best_params.pkl / best_params.json in {data_dir}; add the stage nb1 to tune first"
            )
        tuning = load_tuning_results(tuning_file)
    if isolate:
        for st in stages:
            t0 = time.time()
            cmd = [
                sys.executable,
                "-m",
                "reguq.benchmark",
                str(data_dir),
                str(out_dir),
                "--stages",
                st,
                "--models",
                ",".join(models),
                "--target-label",
                label,
                "--tuning",
                str(tuning_file),
                "--no-isolate",
            ]
            done = subprocess.run(cmd, check=False)
            if done.returncode != 0:
                raise RuntimeError(
                    f"stage {st} failed (exit code {done.returncode}); command: {' '.join(cmd)}"
                )
            log.info(
                "%s done in %.0f s (own process) -> %s", st, time.time() - t0, out_dir / FOLDERS[st]
            )
        return out_dir
    for st in stages:
        t0 = time.time()
        out = out_dir / FOLDERS[st]
        out.mkdir(parents=True, exist_ok=True)
        np.random.seed(0)
        if st == "nb8":
            stage_nb8(data_dir, out, label)
        else:
            globals()[f"stage_{st}"](data, tuning, out, models, label)
        log.info("%s done in %.0f s -> %s", st, time.time() - t0, out)
    return out_dir
