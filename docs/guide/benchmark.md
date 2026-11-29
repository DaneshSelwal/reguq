# Reproducing the benchmark notebooks

`reguq.benchmark` runs the stages of the v2.0 benchmark notebooks
(*Regression_Uncertainty_Quantification_Analysis*) and writes the same outputs: the same folders,
workbook names, sheet names and columns. A dataset run through the library can then be compared
cell by cell with one run through the notebooks.

## Install

```bash
pip install "reguq[benchmark]"          # tree models, MAPIE/PUNCC-free conformal stages
pip install "reguq[benchmark-torch]"    # + CARD, ACP, HCM, AlphaNet, PGBM, TabNet
```

The `benchmark` extra pins the versions the notebooks ran with on Kaggle (numpy 2.1.3,
scikit-learn 1.6.1, lightgbm 4.6.0, xgboost 3.1.2, catboost 1.2.8, gpboost 1.6.1, ngboost 0.5.8).

On macOS, pgbm has to be compiled with OpenMP from Homebrew:
`CPPFLAGS="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" LDFLAGS="-L$(brew --prefix libomp)/lib -lomp" pip install pgbm==2.2.0`.

Notebook 3's Treeffuser and IBUG are not on PyPI. Install them the way the notebook's Kaggle branch does
(`--no-deps`, so their old pins do not downgrade numpy or scikit-learn):

```bash
pip install --no-deps git+https://github.com/DaneshSelwal/treeffuser.git    # tested at 9717581
pip install jaxtyping einops ml-collections
pip install --no-deps git+https://github.com/jjbrophy47/ibug.git            # tested at 3d2357c
pip install --no-deps uncertainty-toolbox==0.1.0 && pip install shapely
```

## Run

```bash
python -m reguq.benchmark DATA_DIR OUT_DIR                      # every stage, the seven core models
python -m reguq.benchmark DATA_DIR OUT_DIR --stages nb5,nb6 --models LightGBM,XGBoost
```

`DATA_DIR` holds `train.csv` and `test.csv` (the target is the last column) and notebook 1's
`best_params.pkl` or `best_params.json`.

| Stage | Notebook | Output folder |
|---|---|---|
| `nb2` | Quantile regression | `quantile_regression/` |
| `nb3` | Probabilistic distributions (NGBoost, PGBM, Treeffuser, IBUG) | `probabilistic_distribution/` |
| `nb4` | CARD | `probabilistic_distribution_card/` |
| `nb5` | Conformal: MAPIE / PUNCC strategies | `conformal_predictions_mapie_puncc/` |
| `nb6` | NexCP, online CP, MFCS, COP, Extreme CP, AlphaNet | `conformal_predictions_nexcp_adaptivecp_mfcs/` |
| `nb7` | Adaptive coverage policies | `conformal_predictions_adaptive_coverage_policies/` |
| `nb8` | Hyperspherical confidence mapping | `hyperspherical_confidence_mapping_hcm/` |

## How parity is achieved

- **Notebook 5** re-implements what MAPIE 0.6 and PUNCC 0.8 compute, read from their source,
  so neither library is needed. One example: MAPIE's split conformal centres on the model fitted on
  *all* training rows, and its bounds are the lower and higher `nanquantile` of the scores with
  no `n + 1` correction.
- **Notebooks 2, 3, 4, 6, 7 and 8**: the notebooks' function cells are copied unchanged into
  `reguq.benchmark._nb*_core`, plus imports. The workbooks they write are therefore the notebooks'
  own. `reguq.benchmark._port.configure` sets the settings that follow the test-set size:
  `N_BINS = max(2, min(10, n_test // 10))` and `COP_T_BURNIN = min(50, n_test // 2)`.

## What "same numbers" means

`tests/parity` compares the library with the stored Concrete outputs of the notebooks.

Parity on Concrete, measured on macOS arm64 against the Kaggle (Linux x86_64) outputs:

| Level | What |
|---|---|
| Exact, 1e-6 on every value | LightGBM, GPBoost and HGBR (pgbm) on notebooks 5 and 6; LightGBM and HGBR on notebook 2; the IBUG-LightGBM mean in notebook 3 |
| Exact to float32 precision (about 1e-5) | CARD (notebook 4), AlphaNet (notebook 6), ACP (notebook 7) and HCM (notebook 8), including every training-curve row; PGBM's full-data fits (notebooks 3, 5 and 6) |
| Exact on Linux x86_64 only, statistical elsewhere | XGBoost, CatBoost, scikit-learn GradientBoosting and NGBoost; TabNet (skipped elsewhere) |
| Statistical everywhere | Treeffuser (notebook 3); the IBUG std |
| Open items, statistical for now | PGBM refits on subsets (MAPIE CV+/J+aB, PUNCC CQR, notebook 6 refits); GPBoost's quantile fits in notebook 2 (about 2 %) |

Why the non-exact cases differ:

- **XGBoost:** its subsampling random stream differs between C++ standard libraries.
- **CatBoost, GradientBoosting and NGBoost:** floating-point rounding differs between CPU types, which
  changes which of two equally good tree splits wins.
- **TabNet:** starts from identical weights and the same epoch-0 loss, then drifts from epoch 1 and ends far
  apart after 100 epochs. Its tests run on Linux x86_64 only.
- **Treeffuser:** its diffusion sampler amplifies tiny float differences in the tree score model. With LightGBM
  the result changes with the thread count and even between two runs on the same machine, so it is compared on
  CRPS, mean std and RMSE (within 25 %).
- **IBUG std:** IBUG takes its std from the k nearest training rows, ranked by an integer leaf-affinity count;
  tied rows are ordered differently.
- **HCM `Bands_95Coverage`:** this sheet sorts on the integer target with an unstable sort, so rows with equal
  targets can appear in a different order. The test compares it after sorting.

Statistical checks compare coverage within 0.08 and mean width within 25 %, unless a test says otherwise.

Run them with `pytest -m parity tests/parity`; add `-m "parity and slow"` for NexCP-Full,
MFCS-Full and the workbook-layout checks.
