# Credits and third-party licenses

reguq is released under the MIT License (see [`LICENSE`](https://github.com/DaneshSelwal/reguq/blob/v1.1.0/LICENSE)). It builds on the open-source work below,
and we thank all of these authors. Every license listed here is permissive and compatible with MIT,
provided its notice is kept, which this file and the copied `LICENSE` files do.

## 1. Code included in reguq (vendored)

This code is shipped inside reguq, under `src/reguq/_vendor/`, with its original license file.
Versions, upstream commits and the exact edits are listed in
[`src/reguq/_vendor/VENDORED.md`](https://github.com/DaneshSelwal/reguq/blob/v1.1.0/src/reguq/_vendor/VENDORED.md).

| Package | License | Copyright |
|---|---|---|
| OptunaHub AutoSampler (`optunahub-registry`, `samplers/auto_sampler`) | MIT | Preferred Networks, Inc. |
| Treeffuser (fork DaneshSelwal/treeffuser of blei-lab/treeffuser) | MIT | Nicolas Beltran, Alessandro Antonio Grande, Achille Nazaret |
| IBUG (jjbrophy47/ibug) | Apache-2.0 | Jonathan Brophy |
| Uncertainty Toolbox 0.1.0 | MIT | uncertainty-toolbox contributors |

The Apache-2.0 license of IBUG requires modified files to carry a notice of the change. The only
change is the import paths in `ibug/classes.py` (`uncertainty_toolbox` became
`reguq._vendor.uncertainty_toolbox`). It is recorded in `VENDORED.md` and in this file.

## 2. Behaviour re-implemented in reguq

`reguq.benchmark.nb5` reproduces the interval computations of these libraries, so that notebook 5's
outputs can be regenerated without them installed. It was written from their documented behaviour
and source, and no code was copied:

| Library | Version reproduced | License | Authors |
|---|---|---|---|
| MAPIE (`MapieRegressor`, `Subsample`) | 0.6.0 | BSD-3-Clause | MAPIE contributors (scikit-learn-contrib; Quantmetry / Capgemini Invent) |
| PUNCC (`SplitCP`, `CVPlus`, `CQR`) | 0.8.0 | MIT | DEEL / IRT Saint Exupéry |

## 3. Dependencies (installed by pip, not included)

reguq imports these packages. Its `benchmark` extras pin them to the versions the v2.0 notebooks ran
with.

| Package | Version pinned by `reguq[benchmark]` | License |
|---|---|---|
| NumPy | 2.1.3 | BSD-3-Clause |
| SciPy | 1.15.3 | BSD-3-Clause |
| pandas | 2.2.3 | BSD-3-Clause |
| scikit-learn | 1.6.1 | BSD-3-Clause |
| LightGBM | 4.6.0 | MIT |
| XGBoost | 3.1.2 | Apache-2.0 |
| CatBoost | 1.2.8 | Apache-2.0 |
| GPBoost | 1.6.1 | Apache-2.0 (includes LightGBM code, MIT) |
| NGBoost | 0.5.8 | Apache-2.0 |
| PyTorch | 2.9.0 | BSD-3-Clause |
| PGBM | 2.2.0 | Apache-2.0 |
| pytorch-tabnet2 (TabNet) | 4.5.3 | MIT |
| Optuna | 4.6.0 | MIT |
| cmaes | 0.12.0 | MIT |
| InterpretML (`interpret`) | 0.7.4 | MIT |
| LIME | 0.2.0.1 | BSD-2-Clause |
| properscoring | 0.1 | Apache-2.0 |
| seaborn | 0.13.2 | BSD-3-Clause |
| matplotlib | >=3.8 | Matplotlib License (PSF-based) |
| openpyxl | >=3.1 | MIT |
| XlsxWriter | >=3.1 | BSD-2-Clause |
| jaxtyping, einops | latest | MIT |
| ml-collections | latest | Apache-2.0 |
| tqdm | latest | MPL-2.0 and MIT |
| shapely | latest | BSD-3-Clause |
| joblib | latest | BSD-3-Clause |

These licenses come from each package's installed metadata (`importlib.metadata`), checked on
2026-11-29. Each package's own repository is the authoritative source.
