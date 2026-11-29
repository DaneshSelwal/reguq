"""Notebook-compatible benchmark pipeline.

``reguq.benchmark`` runs the stages of the v2.0 benchmark notebooks
(Regression_Uncertainty_Quantification_Analysis) with reguq's own estimators
and writes the same Excel outputs (file names, sheet names, columns), so a
dataset processed with the library can be compared cell by cell with one
processed by the notebooks.

Stages
    :mod:`.data`      train/test loading and z-score scaling as in every notebook
    :mod:`.params`    tuned parameters from ``best_params.json`` / ``.pkl``
    :mod:`.models`    the nine notebook regressors and the notebook ``QuantileModel``
    :mod:`.nb2`       notebook 2: quantile regression (13 levels, rearrangement, NLL, CRPS)
    :mod:`.nb3`       notebook 3: NGBoost, PGBM, Treeffuser, IBUG distributions
    :mod:`.nb4`       notebook 4: CARD on each tuned model
    :mod:`.nb5`       notebook 5: MAPIE 0.6 / PUNCC 0.8 strategies, without either library
    :mod:`.nb6`       notebook 6: NexCP, online CP (ACI, FACI, SF-OGD, SAOCP, MFCS), COP, Extreme CP
    :mod:`._nb7_core` notebook 7: ACP (the notebook cells, unchanged)
    :mod:`.nb8`       notebook 8: HCM
    :mod:`.run`       all stages, same folder / workbook / sheet names (``python -m reguq.benchmark``)

The ``_nb*_core`` / ``_nb6_notebook`` modules are the notebooks' function
cells copied unchanged (plus imports), so the workbooks they write are the
notebooks' own; :mod:`._port` sets their test-size-dependent defaults.
"""

from __future__ import annotations

from .data import BenchmarkData, load_dataset
from .params import best_params, load_tuning_results

__all__ = ["BenchmarkData", "best_params", "load_dataset", "load_tuning_results"]
