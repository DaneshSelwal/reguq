"""Notebook 8 (Hyperspherical Confidence Mapping (HCM)), v2.0.

:func:`run` repeats the notebook from the data cells on: split the training CSV
80/20 (``random_state=42``), z-score features and target on the 80 %, train HCM
with the paper's tabular settings (5000 epochs max, batch 64, lr 1e-4,
weight decay 1e-4, patience 200), temperature-scale on the validation rows and
write ``HCM.xlsx`` (plots, paper metrics, secondary metrics,
``Training_History``) plus ``Matrix Evaluation.xlsx``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRAINING_CONFIG = {
    "seed": 42,
    "epochs": 5000,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "patience": 200,
    "print_every": 250,
}


def run(
    folder: str | Path,
    out_dir: str | Path | None = None,
    train: str = "train.csv",
    test: str = "test.csv",
    target_label: str = "Target",
    **config: Any,
) -> dict[str, Any]:
    """Run HCM on ``folder/train.csv`` and ``folder/test.csv``; write the workbooks if ``out_dir``."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from . import _nb8_core as core

    folder = Path(folder)
    train_data, test_data = pd.read_csv(folder / train), pd.read_csv(folder / test)
    core.set_seed(42)
    X_full, y_full = train_data.iloc[:, :-1], train_data.iloc[:, -1]
    X_test, y_test = test_data.iloc[:, :-1], test_data.iloc[:, -1]
    core.N_BINS = max(2, min(10, len(y_test) // 10))
    core.TARGET_LABEL = target_label

    X_tr_raw, X_val_raw, y_tr_raw, y_val_raw = train_test_split(
        X_full, y_full, test_size=0.20, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tr_raw)
    X_val = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test)
    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(y_tr_raw.values.reshape(-1, 1)).astype(np.float32)
    y_val = target_scaler.transform(y_val_raw.values.reshape(-1, 1)).astype(np.float32)
    y_test_array = y_test.values.reshape(-1, 1).astype(np.float32)

    cfg = {**TRAINING_CONFIG, **config}
    model, history, device = core.train_hcm_model(X_train, y_train, X_val, y_val, cfg)
    val_out = core.predict_hcm_outputs(model, X_val, device)
    scale = core.search_temperature_scale(
        val_out["sigma_hat_raw"], np.abs(y_val.reshape(-1) - val_out["mean_prediction"])
    )
    test_out = core.predict_hcm_outputs(model, X_test_scaled, device)
    pred = core.create_predictions_dataframe(test_out, y_test_array, scale, target_scaler)
    result = {
        "predictions": pred,
        "training_history": history,
        "temperature_scale": scale,
        "matrix_evaluation": core.build_matrix_evaluation(pred, model_name="HCM"),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = str(out_dir / "HCM.xlsx")
        # the notebook's cells 25-27, in order (paper/secondary metrics are written twice there too)
        core.generate_and_save_plots(pred, path)
        core.generate_and_save_paper_metrics(pred, path, model_name="HCM")
        core.generate_and_save_secondary_metrics(pred, path, model_name="HCM")
        core.generate_and_save_paper_metrics(pred, path, model_name="HCM")
        if not os.path.exists(path):
            pd.DataFrame().to_excel(path)
        with pd.ExcelWriter(path, engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
            history.to_excel(w, sheet_name="Training_History", index=False)
        core.generate_and_save_secondary_metrics(pred, path, model_name="HCM")
        with pd.ExcelWriter(out_dir / "Matrix Evaluation.xlsx", engine="xlsxwriter") as w:
            result["matrix_evaluation"].to_excel(w, sheet_name="Matrix Evaluation", index=False)
        result["paths"] = [path, str(out_dir / "Matrix Evaluation.xlsx")]
    return result
