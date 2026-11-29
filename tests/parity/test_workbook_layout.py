"""Parity: the workbooks written by ``reguq.benchmark.run`` have the notebooks' sheet names, in order."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

HERE = Path(__file__).parent / "concrete"
LAYOUT = json.loads((HERE / "expected" / "workbook_layout.json").read_text())
pytestmark = pytest.mark.parity

# stage -> (folder, model, workbook); one model per stage keeps the run short
CASES = {
    "nb2": ("quantile_regression", "LightGBM", "LightGBM.xlsx"),
    "nb5": ("conformal_predictions_mapie_puncc", "LightGBM", "LightGBM.xlsx"),
    "nb6": ("conformal_predictions_nexcp_adaptivecp_mfcs", "LightGBM", "LightGBM.xlsx"),
    "nb7": ("conformal_predictions_adaptive_coverage_policies", "LightGBM", "LightGBM.xlsx"),
}
NEEDS = {
    "nb2": ["lightgbm", "matplotlib"],
    "nb5": ["lightgbm", "matplotlib"],
    "nb6": ["lightgbm", "matplotlib", "torch"],
    "nb7": ["lightgbm", "matplotlib", "torch"],
}


@pytest.mark.slow
@pytest.mark.parametrize("stage", list(CASES))
def test_sheet_names_match_notebook(stage, tmp_path):
    for mod in NEEDS[stage]:
        pytest.importorskip(mod)
    openpyxl = pytest.importorskip("openpyxl")
    from reguq.benchmark.run import run

    folder, model, book = CASES[stage]
    run(HERE, tmp_path, stages=[stage], models=[model])
    got = openpyxl.load_workbook(tmp_path / folder / book, read_only=True).sheetnames
    assert got == LAYOUT[folder][book]
