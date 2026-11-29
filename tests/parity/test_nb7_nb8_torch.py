"""Parity: notebook 7 (ACP, LightGBM) and notebook 8 (HCM) vs the stored v2.0 Concrete outputs.

Both train torch networks on CPU. On Concrete they reproduce the Kaggle numbers to
float32 precision (relative 1e-5) on macOS arm64 as well, so this is checked
sheet by sheet. One exception: HCM's ``Bands_95Coverage`` is sorted by the integer
target with the default (unstable) sort, so rows with equal targets can come in
another order; it is compared after sorting by every column.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent / "concrete"
EXP = HERE / "expected"
pytestmark = [pytest.mark.parity, pytest.mark.slow]
RTOL = 1e-4  # float32 networks; observed max 1.3e-5

NB7_SHEETS = [
    "conformal_predictions_ACP_values",
    "acp_final_metrics",
    "acp_training_summary",
    "acp_training_curves",
    "acp_lambda_comparison",
]
NB8_SHEETS = sorted(p.stem.removeprefix("nb8_HCM_") for p in EXP.glob("nb8_HCM_*.csv"))


def _assert_frames_close(
    got: pd.DataFrame, exp: pd.DataFrame, what: str, sort: bool = False
) -> None:
    assert list(got.columns) == list(exp.columns), what
    assert got.shape == exp.shape, what
    if sort:
        got = got.sort_values(list(got.columns)).reset_index(drop=True)
        exp = exp.sort_values(list(exp.columns)).reset_index(drop=True)
    for c in exp.columns:
        if pd.api.types.is_numeric_dtype(exp[c]):
            np.testing.assert_allclose(
                got[c].to_numpy(float),
                exp[c].to_numpy(float),
                rtol=RTOL,
                atol=RTOL,
                err_msg=f"{what} {c}",
            )
        else:
            assert got[c].astype(str).tolist() == exp[c].astype(str).tolist(), f"{what} {c}"


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    from reguq.benchmark.run import run

    out = tmp_path_factory.mktemp("bench")
    run(HERE, out, stages=["nb7", "nb8"], models=["LightGBM"])
    return out


@pytest.mark.parametrize("sheet", NB7_SHEETS)
def test_acp_lightgbm(outputs, sheet):
    got = pd.read_excel(
        outputs / "conformal_predictions_adaptive_coverage_policies" / "LightGBM.xlsx", sheet
    )
    _assert_frames_close(got, pd.read_csv(EXP / f"nb7_LightGBM_{sheet}.csv"), f"ACP {sheet}")


@pytest.mark.parametrize("sheet", NB8_SHEETS)
def test_hcm(outputs, sheet):
    got = pd.read_excel(outputs / "hyperspherical_confidence_mapping_hcm" / "HCM.xlsx", sheet)
    _assert_frames_close(
        got,
        pd.read_csv(EXP / f"nb8_HCM_{sheet}.csv"),
        f"HCM {sheet}",
        sort=(sheet == "Bands_95Coverage"),
    )


def test_hcm_matrix_evaluation(outputs):
    got = pd.read_excel(
        outputs / "hyperspherical_confidence_mapping_hcm" / "Matrix Evaluation.xlsx"
    )
    _assert_frames_close(
        got, pd.read_csv(EXP / "nb8_Matrix_Evaluation_Matrix_Evaluation.csv"), "HCM matrix"
    )
