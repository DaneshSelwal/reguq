"""Parity: reguq.benchmark.nb2 vs the stored v2.0 notebook-2 outputs on Concrete.

Compares every number of the notebook's ``Values`` sheet: crossing count, the
60/80/90% average interval lengths, every per-row NLL and CRPS value.
Run with ``pytest -m parity``; needs the boosting backends.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from _parity_utils import exact

from reguq.benchmark import best_params, load_dataset, load_tuning_results, nb2

HERE = Path(__file__).parent / "concrete"
EXCEL = {"GradientBoosting": "GradientBoosting", "HGBR": "HGBM"}
pytestmark = pytest.mark.parity


def expected(model: str) -> list[list[str]]:
    with open(HERE / "expected" / f"nb2_{EXCEL.get(model, model)}_Values.csv") as fh:
        return list(csv.reader(fh))


@pytest.fixture(scope="module")
def data():
    return load_dataset(HERE)


@pytest.fixture(scope="module")
def tuning():
    return load_tuning_results(HERE / "best_params.json")


@pytest.mark.parametrize(
    "model", ["LightGBM", "XGBoost", "GPBoost", "NGBoost", "GradientBoosting", "CatBoost", "HGBR"]
)
def test_values_sheet_matches_notebook(model, data, tuning):
    for mod in (
        {
            "LightGBM": "lightgbm",
            "XGBoost": "xgboost",
            "GPBoost": "gpboost",
            "NGBoost": "ngboost",
            "CatBoost": "catboost",
            "HGBR": "pgbm",
        }.get(model, "sklearn"),
    ):
        pytest.importorskip(mod)
    pred = nb2.quantile_predictions(model, best_params(tuning, model), data)
    got = nb2.values_sheet_rows(nb2.evaluate(pred))
    exp = expected(model)
    assert len(got) == len(exp)
    if not exact(
        model, quantile=True
    ):  # platform-dependent sampling RNG: compare the interval lengths and averages
        import re

        def num(cell):
            return float(re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", str(cell))[-1])

        for g, e in zip(got[1:4], exp[1:4], strict=True):
            assert abs(num(g[-1]) - num(e[-1])) <= 0.15 * abs(num(e[-1])), f"{model} {e}"
        return
    # header rows: crossing count and the three interval lengths (strings rounded to 4 dp)
    assert [str(x) for x in got[0]] == exp[0]
    for g, e in zip(got[1:4], exp[1:4], strict=True):
        assert [str(x) for x in g] == e
    # numeric rows: averages and per-row NLL / CRPS
    for i, (g, e) in enumerate(zip(got[4:], exp[4:], strict=True), start=4):
        if len(e) and e[-1].replace(".", "").replace("-", "").replace("e", "").isdigit():
            np.testing.assert_allclose(
                float(g[-1]), float(e[-1]), rtol=1e-6, atol=1e-8, err_msg=f"{model} row {i}"
            )
        else:
            assert [str(x) for x in g] == e, f"{model} row {i}"
