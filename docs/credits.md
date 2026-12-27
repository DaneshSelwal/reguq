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

## 2. Dependencies (installed by pip, not included)

reguq uses these packages. The first four are always installed; the others come with the optional extras.

| Package | Version required by reguq | License |
|---|---|---|
| NumPy | >=1.24 | BSD-3-Clause |
| SciPy | >=1.10 | BSD-3-Clause |
| pandas | >=2.0 | BSD-3-Clause |
| scikit-learn | >=1.3 | BSD-3-Clause |
| LightGBM | >=4.0 | MIT |
| XGBoost | >=2.0 | Apache-2.0 |
| CatBoost | >=1.2 | Apache-2.0 |
| GPBoost | >=1.5 | Apache-2.0 (includes LightGBM code, MIT) |
| NGBoost | >=0.5 | Apache-2.0 |
| PyTorch | >=2.0 | BSD-3-Clause |
| PGBM | >=2.2 | Apache-2.0 |
| pytorch-tabnet (TabNet) | >=4.1 | MIT |
| MAPIE | >=1.0 | BSD-3-Clause |
| PUNCC | >=0.8 | MIT |
| Optuna | >=3.6 | MIT |
| LIME | >=0.2 | BSD-2-Clause |
| matplotlib | >=3.7 | Matplotlib License (PSF-based) |
| openpyxl | >=3.1 | MIT |
| XlsxWriter | >=3.1 | BSD-2-Clause |
| jaxtyping | >=0.2.19 | MIT |
| einops | >=0.8 | MIT |
| ml-collections | >=0.1.1 | Apache-2.0 |
| tqdm | >=4.66 | MPL-2.0 and MIT |
| shapely | >=2.0 | BSD-3-Clause |
| joblib | >=1.3 | BSD-3-Clause |

These licenses come from each package's installed metadata (`importlib.metadata`), checked on
2026-11-29; those of pytorch-tabnet, MAPIE and PUNCC come from their PyPI or GitHub pages, checked on
2026-12-27. Each package's own repository is the authoritative source.
