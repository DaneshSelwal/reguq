# Jackknife+, CV+ and Jackknife+-after-bootstrap

Split conformal wastes data: the calibration part is not used for fitting. Resampling methods
use every point for both fitting and calibration, at the cost of \(K\) or \(B\) refits.

## CV+ and Jackknife+: `CrossConformalRegressor`

Barber, Candès, Ramdas & Tibshirani (2021). Split the data into \(K\) folds and fit
\(\hat\mu_{-k}\) without fold \(k\). For a point \(i\) in fold \(k(i)\), let
\(R_i=|Y_i-\hat\mu_{-k(i)}(X_i)|\). Then

\[
\hat C^{+}(x)=\Big[\hat q^{-}_{\alpha}\{\hat\mu_{-k(i)}(x)-R_i\},\ \hat q^{+}_{\alpha}\{\hat\mu_{-k(i)}(x)+R_i\}\Big],
\]

where \(\hat q^{+}_\alpha\) is the \(\lceil(1-\alpha)(n+1)\rceil\)-th smallest value and
\(\hat q^{-}_\alpha\) the \(\lfloor\alpha(n+1)\rfloor\)-th smallest. `n_splits="loo"` gives the
Jackknife+ (\(K=n\)).

| `method` | Interval | Guarantee |
|---|---|---|
| `"plus"` | above | Jackknife+ ≥ 1−2α; CV+ ≥ 1−2α − \(\min\{\tfrac{2(1-1/K)}{n/K+1},\tfrac{1-K/n}{K+1}\}\) |
| `"minmax"` | \([\min_k\hat\mu_{-k}(x)-\hat q,\ \max_k\hat\mu_{-k}(x)+\hat q]\) | ≥ 1−α |

In practice the "plus" intervals cover close to 1−α; the 1−2α bound is the worst case.

`shuffle=False` keeps the folds contiguous for time-ordered data. The pipeline sets this
automatically when `time_ordered=True`.

## Jackknife+-after-bootstrap: `JackknifePlusAfterBootstrapRegressor`

Kim, Xu & Barber (2020). Fit \(B\) bootstrap models. For each point \(i\), aggregate only the models
whose bootstrap sample **did not** contain \(i\) (out-of-bag):
\(\hat\mu_{-i}=\mathrm{agg}\{\hat\mu_b: i\notin \text{bag}_b\}\). Then form the Jackknife+ interval
above with \(R_i=|Y_i-\hat\mu_{-i}(X_i)|\). This costs \(B\) fits instead of \(n\). The guarantee
≥ 1−2α holds when \(B\) is drawn from a binomial distribution as in the paper; a fixed \(B\) is the
usual practical approximation.

`aggregation` is `"mean"` or `"median"`. A point that is in every bag has no out-of-bag models; this
is unlikely for \(B\ge 20\) and raises an error rather than being skipped silently.

!!! danger "v1.2 notebook errors"
    The old "J+aB" used **in-bag** residuals, and the old "CV+" averaged each fold's interval end
    points. Neither is the named method (audit NX-3). The MAPIE-based "J+aB" was actually J-minmax-aB
    (audit MP-3).

## Worked example: CV+ with 3 folds and 9 points

The three fold models predict at a test point \(x\):
\(\hat\mu_{-1}(x)=10\), \(\hat\mu_{-2}(x)=11\), \(\hat\mu_{-3}(x)=12\). The out-of-fold residuals are

| Fold | \(R_i\) | \(\hat\mu_{-k}(x)+R_i\) | \(\hat\mu_{-k}(x)-R_i\) |
|---|---|---|---|
| 1 | 1, 2, 1 | 11, 12, 11 | 9, 8, 9 |
| 2 | 2, 3, 1 | 13, 14, 12 | 9, 8, 10 |
| 3 | 1, 1, 2 | 13, 13, 14 | 11, 11, 10 |

With \(n=9\) and \(\alpha=0.1\):

* upper end: the \(\lceil0.9\times10\rceil=9\)th smallest of the nine upper values
  (11, 11, 12, 12, 13, 13, 13, 14, 14), which is 14;
* lower end: the \(\lfloor0.1\times10\rfloor=1\)st smallest of the lower values
  (8, 8, 9, 9, 9, 10, 10, 11, 11), which is 8.

So \(\hat C^+(x)=[8,\ 14]\). The worst-case CV+ bound is
\(1-2\alpha-\min\{\tfrac{2(1-1/3)}{9/3+1},\tfrac{1-3/9}{3+1}\}=0.8-\min\{0.333,0.167\}=0.633\). In
practice coverage is close to 0.9.

**Out-of-bag models in J+aB.** For large \(n\), a point is left out of a bootstrap sample with
probability \((1-1/n)^n\approx e^{-1}=0.368\). With \(B=20\) bags, each point has about
\(20\times0.368\approx7.4\) out-of-bag models. The chance that a point is in all 20 bags is
\(0.632^{20}\approx10^{-4}\), which is why reguq raises an error instead of silently skipping it.
