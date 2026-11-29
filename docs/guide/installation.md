# Installation

reguq needs Python ≥ 3.10. Installing from source compiles one small C extension (for the vendored
IBUG); without a C compiler the install still succeeds and only IBUG is unavailable.

```bash
pip install "git+https://github.com/DaneshSelwal/reguq"          # core
pip install "reguq[boosting,tuning] @ git+https://github.com/DaneshSelwal/reguq"
```

Once released on PyPI, use `pip install reguq` and `pip install "reguq[boosting,tuning]"`.

## Optional extras

The core install has four dependencies (numpy, scipy, pandas, scikit-learn). Everything else is
optional. If an estimator needs a missing backend, it raises an `ImportError` that names the extra to
install.

| Extra | Installs | Needed for |
|---|---|---|
| `boosting` | lightgbm, xgboost, catboost | boosted base models and quantile objectives |
| `gpboost` | gpboost | GPBoost base model |
| `ngboost` | ngboost | `NGBoostRegressor` |
| `pgbm` | pgbm, torch | `PGBMRegressor` (**Python ≤ 3.11** and **scikit-learn < 1.9**: pgbm 2.x does not support newer versions; `reguq[benchmark]` pins compatible ones) |
| `torch` | torch | `CARDRegressor`, `HCMRegressor`, ACP with `policy="mlp"` |
| `tabnet` | pytorch-tabnet, torch | `TabNetRegressor` |
| `qrf` | quantile-forest | `QuantileForestRegressor` (install a quantile-forest release built for your scikit-learn; 1.5 needs scikit-learn ≥ 1.9) |
| `treeffuser` | jaxtyping, einops, ml-collections, tqdm, lightgbm | `TreeffuserRegressor` (Treeffuser itself is included in reguq) |
| `ibug` | shapely, matplotlib, joblib | IBUG (included in reguq; its C extension is compiled at install time) |
| `benchmark` | the v2.0 notebooks' exact versions of numpy, scikit-learn, the boosting libraries, optuna, interpret, … | [reproducing the benchmark notebooks](benchmark.md) |
| `benchmark-torch` | torch 2.9.0, pgbm 2.2.0, pytorch-tabnet2 4.5.3 | the torch-based notebook stages (CARD, ACP, HCM, AlphaNet, PGBM, TabNet) |
| `tuning` | optuna, optunahub | `reguq.tuning`, pipeline tuning |
| `report` | matplotlib, openpyxl, XlsxWriter, PyYAML | `reguq.reporting`, YAML configs |
| `mapie`, `puncc` | mapie, puncc | cross-checking against other libraries |
| `explain` | shap, lime | model explanations |
| `all` | everything above | |
| `docs`, `dev` | MkDocs; pytest, ruff, mypy, pre-commit | contributing |

!!! tip "CPU-only torch"
    For a smaller install, install the CPU torch wheel before the extras:
    `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Verifying the install

```bash
python -c "import reguq, sys; print(reguq.__version__); assert 'torch' not in sys.modules"
```

## Offline environments (e.g. Kaggle without internet)

Build the wheel with `pip wheel --no-deps .`, then download the backend wheels for the target platform:

```bash
pip download --no-deps --only-binary=:all: --platform manylinux_2_28_x86_64 \
    --python-version 3.13 --implementation cp -d wheels ngboost lifelines quantile-forest gpboost
```

Upload them as a dataset and install with `pip install --no-index --find-links wheels --no-deps …`.
