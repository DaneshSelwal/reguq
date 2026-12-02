# Reproducing the benchmark notebooks

`reguq.benchmark` runs the stages of the v2.0 benchmark notebooks
(*Regression_Uncertainty_Quantification_Analysis*) and writes the same outputs: the same folders,
workbook names, sheet names and columns. A dataset run through the library can then be compared
cell by cell with one run through the notebooks.

## Install

```bash
pip install "reguq[benchmark] @ git+https://github.com/DaneshSelwal/reguq@v1.1.0"
pip install "reguq[benchmark,benchmark-torch] @ git+https://github.com/DaneshSelwal/reguq@v1.1.0"  # + CARD, ACP, HCM, AlphaNet, PGBM, TabNet
```

This is everything. Code that the notebooks downloaded or installed from git is included in
reguq (`reguq._vendor`): the OptunaHub AutoSampler, Treeffuser, IBUG and Uncertainty Toolbox, each at
the exact version the notebooks used and with its own license (see
[`VENDORED.md`](https://github.com/DaneshSelwal/reguq/blob/v1.1.0/src/reguq/_vendor/VENDORED.md)).
MAPIE and PUNCC are not needed: notebook 5's intervals are re-implemented.

The `benchmark` extra pins the versions the notebooks ran with on Kaggle (numpy 2.1.3,
scikit-learn 1.6.1, lightgbm 4.6.0, xgboost 3.1.2, catboost 1.2.8, gpboost 1.6.1, ngboost 0.5.8).

On macOS, pgbm has to be compiled with OpenMP from Homebrew:
`CPPFLAGS="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" LDFLAGS="-L$(brew --prefix libomp)/lib -lomp" pip install pgbm==2.2.0`.

## Run

```bash
python -m reguq.benchmark DATA_DIR OUT_DIR                      # notebooks 2-8, the seven core models
python -m reguq.benchmark DATA_DIR OUT_DIR --stages nb5,nb6 --models LightGBM,XGBoost
python -m reguq.benchmark DATA_DIR OUT_DIR --stages nb1,nb2,nb3,nb4,nb5,nb6,nb7,nb8   # tune first
```

`DATA_DIR` holds `train.csv` and `test.csv` (the target is the last column). Without `nb1`, it also
needs notebook 1's `best_params.pkl` or `best_params.json`. With `nb1`, the tuning runs first and the
later stages use its results.

| Stage | Notebook | Output folder |
|---|---|---|
| `nb1` | Optuna AutoSampler tuning: 10 models × 8 pruners × 50 trials, 5-fold CV (about 100 min on Kaggle CPU for Concrete) | `hyperparameter_tuning/` |
| `nb2` | Quantile regression | `quantile_regression/` |
| `nb3` | Probabilistic distributions (NGBoost, PGBM, Treeffuser, IBUG) | `probabilistic_distribution/` |
| `nb4` | CARD | `probabilistic_distribution_card/` |
| `nb5` | Conformal: MAPIE / PUNCC strategies | `conformal_predictions_mapie_puncc/` |
| `nb6` | NexCP, online CP, MFCS, COP, Extreme CP, AlphaNet | `conformal_predictions_nexcp_adaptivecp_mfcs/` |
| `nb7` | Adaptive coverage policies | `conformal_predictions_adaptive_coverage_policies/` |
| `nb8` | Hyperspherical confidence mapping | `hyperspherical_confidence_mapping_hcm/` |

## On Kaggle

In a Kaggle notebook with internet enabled:

```python
!pip install -q "reguq[benchmark,benchmark-torch] @ git+https://github.com/DaneshSelwal/reguq@v1.1.0"
!pip uninstall -y -q torchaudio torchvision   # Kaggle's copies are built for its own torch, not 2.9.0
from reguq.benchmark.run import run
run("/kaggle/input/my-data", "/kaggle/working/out", stages=["nb2", "nb5"], target_label="My target")
```

The `pip uninstall` line matters. reguq pins torch 2.9.0, and Kaggle's preinstalled torchaudio and
torchvision are built for Kaggle's torch version. reguq needs neither, but a torch library that probes
for torchaudio then fails with `OSError: Could not load this library: .../_torchaudio.abi3.so`.

Each stage runs in its own fresh Python process (`python -m reguq.benchmark ... --no-isolate`), as each
notebook runs in its own kernel. In one shared process, notebook 3 changed process-wide state that
notebook 4's long CARD training then picked up: on streamflow, notebook 4 run after notebook 3 drifted by
up to 0.09, while run on its own it matched the stored results exactly. Pass `isolate=False` (CLI:
`--no-isolate`) to run everything in the calling process.

Use a **CPU** session to compare with the stored results. They were computed on CPU: on a T4 GPU,
CARD and HCM drift by about 1e-6 to 1e-5, while on CPU they match exactly.

Kaggle runs on Linux x86_64, the platform the stored notebook outputs come from, so every model
that is "exact on Linux x86_64" below reproduces exactly there.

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

### Measured on Kaggle (Linux x86_64, CPU), 2026-11-29

Every workbook written by reguq 1.1.0 against the stored v2.0 notebook outputs, on two datasets: water
quality EWQI (47 training rows) and pile (81). "Exact" means the same sheets, and every numeric value
equal (relative difference 0, at most 1e-15).

| Notebook | EWQI | Pile |
|---|---|---|
| 1 Tuning | workbook layout identical (14 and 30 sheets); 51-62 of 80 (model, pruner) choices identical between runs | layout identical; 57 of 80 identical |
| 2 Quantile regression | 9/9 exact | 9/9 exact |
| 3 Probabilistic | IBUG exact; PGBM within 0.5 % | IBUG exact; PGBM within 0.1 % |
| 4 CARD | 8/9 exact | 8/9 exact |
| 5 MAPIE / PUNCC | 8/9 exact | 8/9 exact |
| 6 NexCP / online CP | 8/9 exact | 8/9 exact |
| 7 ACP | 9/9 exact | 9/9 exact |
| 8 HCM | exact | exact |

What is not exact, and why:

- **NGBoost** is not reproducible, not even by the notebook itself (see below), and neither are the
  NGBoost rows of notebooks 3 to 6.
- **Treeffuser** uses a stochastic sampler.
- **TabNet, notebooks 5 and 6, noise:** reguq gives the same result on every run, and TabNet is exact in noise
  notebooks 4 and 7 with the same tuned parameters. The stored notebook 5 and 6 TabNet results, however,
  differ on every row (up to 20.8). The notebook runs TabNet with `device_name="auto"`, which uses CUDA when
  a GPU is present, so this session most likely ran on a GPU. This is not yet confirmed.
- **PGBM, notebook 6, scour:** reguq is deterministic here (two runs were identical), but the base PGBM
  prediction differs from the stored one on 1 of 78 test rows, and the conformal intervals built on it
  differ by up to 6.5 %. The notebook runs PGBM on `cuda` whenever a GPU is present, and EWQI and pile match
  exactly on CPU, so these stored results were probably computed on a GPU. This is not yet confirmed: no GPU
  run had been done when this was written.
- **GPBoost, CARD and the torch models when stages share a process** (fixed): in reguq 1.1.0 every stage
  ran in the calling process, and process-wide state left by one stage changed later ones (GPBoost in
  notebook 5, every model in notebook 4, TabNet and PGBM in notebook 7). Each stage now runs in its own
  process and these match exactly; for example sediment_load and noise notebook 5 GPBoost, and streamflow
  notebooks 4, 7 and 8.
- **Notebook 1:** the HyperbandPruner studies are unnamed, so Optuna names them `no-name-<uuid4>`, and
  Hyperband assigns trials to brackets by a hash of that name. Their result therefore changes on every
  run. NGBoost's tuning is also affected, and some Random Forest and TabNet choices differ.

### Earlier measurement: Concrete on macOS arm64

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
- **NGBoost:** not reproducible, not even by the notebook itself. Its default base learner is a
  `DecisionTreeRegressor` with `random_state=None`, so equally good splits are broken at random, and
  `random_state=42` on `NGBRegressor` does not fix them. On the EWQI dataset (47 training rows), two fits
  with identical settings in the same Kaggle session gave predictions up to 38 apart; with a seeded base tree
  they were identical. NGBoost, and CARD built on NGBoost, is therefore compared statistically on every
  platform. To make your own runs repeatable, pass
  `Base=DecisionTreeRegressor(criterion="friedman_mse", max_depth=3, random_state=0)`.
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
