---
title: Overview
description: >-
  reguq is a Python library that turns any scikit-learn style regressor into one that returns prediction
  intervals or predictive distributions: conformal prediction, online conformal prediction, quantile regression
  and probabilistic models, each implemented as its paper defines it and checked by Monte-Carlo tests.
---

<p align="center"><img src="assets/reguq.png" width="380" alt="reguq"></p>

# reguq

**Regression uncertainty quantification with tested guarantees.** `reguq` is a Python library that turns any
scikit-learn style regressor (LightGBM, XGBoost, CatBoost, GPBoost, gradient boosting, random forest, TabNet, …)
into one that returns a **prediction interval** or a full **predictive distribution**. It implements split and
resampling conformal prediction (split CP, CQR, CV+, jackknife+, jackknife+-after-bootstrap), conformal prediction
for non-exchangeable and time-ordered data (NexCP, ACI, DtACI, SF-OGD, SAOCP), adaptive coverage policies,
extreme-value tails, quantile regression and probabilistic models (NGBoost, PGBM, IBUG, CARD, HCM, Treeffuser).
Each method follows its original paper, states what it guarantees and under which assumptions, and is checked by
Monte-Carlo tests.

```python
from lightgbm import LGBMRegressor
from reguq.conformal import SplitConformalRegressor
from reguq.metrics import interval_report

cp = SplitConformalRegressor(LGBMRegressor(), random_state=0).fit(X_train, y_train)
interval = cp.predict_interval(X_test, alpha=0.1)        # (n, 2), at least 90 % coverage
print(interval_report(y_test, interval, alpha=0.1))       # coverage, width, interval score, ...
```

<div class="grid cards" markdown>

- **[Getting started](guide/quickstart.md)**
  Installation, a first interval in five lines, and how to choose a method for your data.

- **[Methods](methods/conformal-foundations.md)**
  The theory of every method: the formulas, what is guaranteed and under which assumptions.

- **[Use case: sediment load](use-cases/sediment-load.md)**
  A time series with a regime change; 6 tuned regressors and 18 methods on 365 test days.

- **[API reference](api/conformal.md)**
  Every estimator, metric and helper, generated from the docstrings.

</div>

## Methods at a glance

<p class="table-caption" markdown="span">**Table 1.** Method families in reguq and what each guarantees.</p>

| Family | Methods | Guarantee |
|---|---|---|
| [Split conformal and CQR](methods/split-cqr.md) | absolute and normalized scores, CQR (symmetric or per tail) | finite-sample marginal coverage ≥ 1−α |
| [Resampling conformal](methods/resampling.md) | Jackknife+, CV+, minmax, Jackknife+-after-bootstrap | ≥ 1−2α (plus), ≥ 1−α (minmax) |
| [Non-exchangeable](methods/nexcp.md) | weighted NexCP | ≥ 1−α − drift term |
| [Online](methods/online.md) | ACI, DtACI/FACI, SF-OGD, SAOCP, online NexCP | long-run miscoverage → α for any sequence (ACI, DtACI) |
| [Extreme tails](methods/extreme.md) | POT/GPD on conformity scores | none (semi-parametric extrapolation) |
| [Adaptive coverage](methods/acp.md) | ACP (data-dependent α̃) | post-hoc \(\mathbb E[P(\text{miss}\mid\tilde\alpha)/\tilde\alpha]\le 1\) |
| [Quantile regression](methods/quantile.md) | boosted/linear quantiles + rearrangement, QRF, TabNet | none alone; wrap in CQR |
| [Probabilistic](methods/probabilistic.md) | NGBoost, PGBM, IBUG, CARD, HCM, Treeffuser | model-based; conformalize via `StdEstimator` |

A conformal method needs only a fitted regressor and held-out data; its coverage guarantee holds whatever the model.
Quantile and probabilistic models describe the whole conditional distribution, but their intervals are only as
reliable as the fitted model; wrapping them in a conformal step (CQR, or a normalized score with
`StdEstimator`) restores a finite-sample guarantee. [Choosing a method](guide/choosing.md) explains which family fits
which kind of data.

## What makes the results reliable

* **The test set is touched once.** Hyperparameters are tuned by cross-validation on the training data, and the
  calibration data is held out from the training data inside `fit`.
* **Time is respected.** `time_ordered=True` disables every shuffle, and the online methods are strictly causal: the
  interval at time *t* depends only on outcomes before *t*. A test enforces this.
* **Guarantees are tested.** Monte-Carlo tests check the coverage that each method's paper claims, on data where the
  claim must hold.
* **No silent fallbacks.** If a method cannot run, reguq raises an error; it never substitutes a different method
  under the same name.
* **Light core.** `import reguq` loads only numpy, scipy, pandas and scikit-learn. Each backend (LightGBM, torch, …) is
  an optional extra, imported only when used.

## Reproducing the benchmark study

`python -m reguq.benchmark DATA_DIR OUT_DIR` runs the eight notebooks of the
[Regression Uncertainty Quantification Benchmark](https://daneshselwal.github.io/Regression-UQ-Benchmark/) on any
dataset and writes the same Excel workbooks. See [Reproducing the benchmark notebooks](guide/benchmark.md).

## Why a rewrite

reguq 1.x replaces the code used in the v1.2 analysis notebooks. A line-by-line audit found that several methods did
not compute what their names said, and that hyperparameters had been selected on the test set. The full list, with
the corrected formulas, is in the [audit](audit/notebooks-v1.2.md).

## Where things are

| What | Where |
|---|---|
| Source code, tests, examples | [GitHub](https://github.com/DaneshSelwal/reguq): `src/reguq/`, `tests/`, `examples/` |
| Installation and first steps | [Installation](guide/installation.md), [Quick start](guide/quickstart.md) |
| Theory of each method | [Methods](methods/conformal-foundations.md) |
| Papers behind the methods | [Bibliography](bibliography.md) |
| Release notes | [Changelog](changelog.md) |

## Citing

Cite reguq with the repository's
[`CITATION.cff`](https://github.com/DaneshSelwal/reguq/blob/v1.1.0/CITATION.cff), **and** cite the papers of the
methods you use, which are listed in the [bibliography](bibliography.md).
