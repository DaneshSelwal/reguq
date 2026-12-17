<p align="center"><img src="docs/assets/reguq.png" width="380" alt="reguq"></p>

# reguq: regression uncertainty quantification with tested guarantees

[![Website](https://img.shields.io/badge/website-documentation-3f51b5)](https://daneshselwal.github.io/reguq/)
[![CI](https://github.com/DaneshSelwal/reguq/actions/workflows/ci.yml/badge.svg)](https://github.com/DaneshSelwal/reguq/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/reguq)](https://pypi.org/project/reguq/)
[![Release](https://img.shields.io/github/v/release/DaneshSelwal/reguq?sort=semver)](https://github.com/DaneshSelwal/reguq/releases)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

`reguq` is a Python library that turns any scikit-learn style regressor into one that returns **prediction
intervals** or full **predictive distributions**. Every method is implemented as its original paper defines it,
and the guarantee it claims is checked by Monte-Carlo tests.

| Family | Methods | Guarantee |
|---|---|---|
| Split conformal and CQR | absolute and normalized scores, CQR | finite-sample coverage ≥ 1−α |
| Resampling conformal | Jackknife+, CV+, minmax, jackknife+-after-bootstrap | ≥ 1−2α (plus), ≥ 1−α (minmax) |
| Non-exchangeable and online conformal | NexCP, ACI, DtACI/FACI, SF-OGD, SAOCP, online NexCP | drift-bounded or long-run coverage |
| Adaptive coverage and extreme tails | ACP, POT/GPD tail extrapolation | post-hoc; none (semi-parametric) |
| Quantile regression | multi-quantile with rearrangement, quantile regression forest | none alone; wrap in CQR |
| Probabilistic models | NGBoost, PGBM, IBUG, CARD, HCM, Treeffuser | model-based; can be conformalized |

**→ Theory, guarantees, API reference and a worked use case: [documentation website](https://daneshselwal.github.io/reguq/)**

## Install

```bash
pip install reguq              # core
pip install "reguq[all]"       # every optional backend
```

The core needs only numpy, scipy, pandas and scikit-learn; every backend (LightGBM, torch, …) is an optional extra
([installation](https://daneshselwal.github.io/reguq/guide/installation/)).

## Quick start

```python
from lightgbm import LGBMRegressor
from reguq.conformal import SplitConformalRegressor
from reguq.metrics import interval_report

cp = SplitConformalRegressor(LGBMRegressor(), random_state=0).fit(X_train, y_train)
interval = cp.predict_interval(X_test, alpha=0.1)        # (n, 2), at least 90 % coverage
print(interval_report(y_test, interval, alpha=0.1))       # coverage, width, interval score, ...
```

For time series pass `time_ordered=True`; the online methods are strictly causal. See the
[quick start](https://daneshselwal.github.io/reguq/guide/quickstart/) and
[choosing a method](https://daneshselwal.github.io/reguq/guide/choosing/).

## Repository layout

```text
src/reguq/          the library: conformal, quantile, probabilistic, metrics, splits, models, tuning,
                    pipeline (reguq-run), benchmark (notebook reproduction), _vendor (third-party code)
tests/              unit, statistical (Monte-Carlo coverage) and parity tests
examples/           quick start script and the sediment-load use-case notebook
docs/               website source (MkDocs), audit of the v1.2 notebooks
tools/              figure script of the documentation
```

## Reproducing the benchmark study

`python -m reguq.benchmark DATA_DIR OUT_DIR` runs the eight notebooks of the
[Regression Uncertainty Quantification Benchmark](https://github.com/DaneshSelwal/Regression-UQ-Benchmark) on any
dataset and writes the same Excel workbooks
([guide](https://daneshselwal.github.io/reguq/guide/benchmark/)).

## Version 1.1.1

Version 1.x replaces the 0.2 code, whose methods had the problems documented in the
[audit of the v1.2 notebooks](docs/audit/notebooks-v1.2.md). Release notes: [CHANGELOG.md](CHANGELOG.md).

## Citation

See [`CITATION.cff`](CITATION.cff), and cite the papers of the methods you use
([bibliography](https://daneshselwal.github.io/reguq/bibliography/)).

## Authors

* **Danesh Selwal**: author and maintainer.
* **Claude (Anthropic)**, AI assistant (Claude Opus models in Claude Code): contributed under the author's direction.
  Details: [Authors](https://daneshselwal.github.io/reguq/authors/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and the rules every method must follow.

## License

[MIT](LICENSE). The vendored code in `src/reguq/_vendor/` keeps its own MIT or Apache-2.0 license; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the
[credits](https://daneshselwal.github.io/reguq/credits/).
