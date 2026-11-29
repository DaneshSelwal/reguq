"""Parity: notebook 6's AlphaNet (learned-alpha conformal, torch) for LightGBM vs the stored Concrete outputs.

Matches to float32 precision on macOS arm64 too; ``Total_time_sec`` is wall-clock time and not compared.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from test_nb7_nb8_torch import _assert_frames_close

HERE = Path(__file__).parent / "concrete"
pytestmark = [pytest.mark.parity, pytest.mark.slow]


def test_alphanet_lightgbm(tmp_path):
    pytest.importorskip("torch")
    from lightgbm import LGBMRegressor

    from reguq.benchmark import _nb6_alphanet as ant
    from reguq.benchmark import _port, best_params, load_dataset, load_tuning_results

    d = load_dataset(HERE)
    p = best_params(load_tuning_results(HERE / "best_params.json"), "LightGBM")
    _port.configure(ant, len(d.y_test), d.target_name)
    path = tmp_path / "LightGBM.xlsx"
    ant.conformal_predictions_AlphaNet(
        model_class=LGBMRegressor,
        model_params=p,
        X_train=d.X_train,
        y_train=d.y_train,
        X_test=d.X_test,
        y_test=d.y_test,
        model_name="LightGBM",
        excel_file_path=str(path),
        alpha=0.1,
    )
    for sheet in ("AlphaNet_Summary", "AlphaNet_Values"):
        got = pd.read_excel(path, sheet).drop(columns=["Total_time_sec"], errors="ignore")
        exp = pd.read_csv(HERE / "expected" / f"nb6_LightGBM_{sheet}.csv").drop(
            columns=["Total_time_sec"], errors="ignore"
        )
        _assert_frames_close(got, exp, f"AlphaNet {sheet}")
