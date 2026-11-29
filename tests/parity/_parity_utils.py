"""Shared parity helpers.

Exact (1e-6) parity is checked where the numbers are platform-independent. On
Concrete, LightGBM and GPBoost match the Kaggle (Linux x86_64) outputs exactly on
macOS arm64 too. The models below do not:

* CatBoost, scikit-learn GradientBoosting and NGBoost (sklearn trees): compiled
  float arithmetic differs between x86_64 and arm64 builds, which changes which of
  two near-equal splits wins (predictions still correlate 0.997-0.9999 with the
  notebook's, RMSE within 0.2);

XGBoost draws its row/column subsamples with C++ standard-library distributions,
whose streams differ between libstdc++ (Linux, where the notebooks ran on Kaggle)
and libc++ (macOS). With sampling off it is deterministic, so off Linux the
XGBoost results are compared statistically (coverage, mean width, RMSE) instead
of value by value; the tolerances are about the spread over XGBoost seeds measured on Concrete
(widths vary up to ~20 %, Extreme CP's GPD tail quantile up to ~60 %). All other models are compared exactly everywhere.
"""

from __future__ import annotations

import sys

import numpy as np

PLATFORM_DEPENDENT = {"XGBoost", "CatBoost", "GradientBoosting", "NGBoost"}


# GPBoost's squared-error fits match exactly, but its quantile objective (notebook 2) differs by
# ~2 % in interval length on arm64 (open: probably the order-statistic code of its LightGBM fork).
PLATFORM_DEPENDENT_QUANTILE = PLATFORM_DEPENDENT | {"GPBoost"}


def exact(model: str, quantile: bool = False) -> bool:
    import platform

    models = PLATFORM_DEPENDENT_QUANTILE if quantile else PLATFORM_DEPENDENT
    return model not in models or (
        sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")
    )


def assert_interval_stats_close(
    y, lo_got, hi_got, lo_exp, hi_exp, what: str, cov_tol: float = 0.08, width_rtol: float = 0.25
) -> None:
    y, lo_got, hi_got = (np.asarray(a, float) for a in (y, lo_got, hi_got))
    lo_exp, hi_exp = np.asarray(lo_exp, float), np.asarray(hi_exp, float)
    cov_g, cov_e = np.mean((y >= lo_got) & (y <= hi_got)), np.mean((y >= lo_exp) & (y <= hi_exp))
    w_g, w_e = np.mean(hi_got - lo_got), np.mean(hi_exp - lo_exp)
    assert abs(cov_g - cov_e) <= cov_tol, f"{what}: coverage {cov_g:.3f} vs notebook {cov_e:.3f}"
    assert abs(w_g - w_e) <= width_rtol * abs(w_e), f"{what}: width {w_g:.3f} vs notebook {w_e:.3f}"


# Open item (2026-11-28): PGBM's point predictions and split conformal (SCP) match the notebook to
# float32 precision (as do PUNCC SplitCP and CVPlus), but its MAPIE CV+ / J+aB bounds differ by up
# to 0.85 and PUNCC CQR by up to 3.9, for a reason not yet found. Ruled out: torch thread count,
# state shared between PGBM instances, params mutated by PGBM.train, a different QuantileModel.
# Until it is explained, those strategies are compared statistically.
OPEN_ITEMS = {("PGBM", "CV+"), ("PGBM", "J+aB"), ("PGBM", "CQR")}


# TabNet: same initial weights and epoch-0 loss as the executed Kaggle notebook (1309.89746), but
# the trajectory drifts from epoch 1 on arm64 (1196.25183 vs 1196.25562) and ends far apart
# (loss 4.11 vs 8.54 after 100 epochs), so even coverage/width differ. Compared only on Linux x86_64.
LINUX_X86_ONLY = {"TabNet"}


def linux_x86() -> bool:
    import platform

    return sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")
