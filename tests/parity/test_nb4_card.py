"""Parity: notebook 4 (CARD guided by LightGBM) vs the stored v2.0 Concrete outputs.

CARD trains a float32 diffusion network for 60 000 steps and draws 1000 samples per
test row; on Concrete the library reproduces the Kaggle workbook to ~3e-7 on macOS
arm64 too. About two minutes on 10 CPU cores.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from test_nb7_nb8_torch import _assert_frames_close

HERE = Path(__file__).parent / "concrete"
EXP = HERE / "expected"
SHEETS = sorted(p.stem.removeprefix("nb4_LightGBM_") for p in EXP.glob("nb4_LightGBM_*.csv"))
pytestmark = [pytest.mark.parity, pytest.mark.slow]


@pytest.fixture(scope="module")
def workbook(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    from reguq.benchmark.run import run

    out = tmp_path_factory.mktemp("card")
    run(HERE, out, stages=["nb4"], models=["LightGBM"])
    return out / "probabilistic_distribution_card" / "LightGBM.xlsx"


@pytest.mark.parametrize("sheet", SHEETS)
def test_card_lightgbm(workbook, sheet):
    got = pd.read_excel(workbook, sheet)
    _assert_frames_close(got, pd.read_csv(EXP / f"nb4_LightGBM_{sheet}.csv"), f"CARD {sheet}")
