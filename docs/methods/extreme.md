# Extreme-value tails (POT/GPD)

`ExtremeValueConformalRegressor` and `gpd_tail_quantile`.

When α is small relative to \(n_{\text{cal}}\), the conformal quantile becomes a single extreme order
statistic (or \(+\infty\) when \(\alpha<1/(n+1)\)). Peaks-over-threshold extrapolation smooths the
tail with a generalized Pareto distribution (GPD; Pickands 1975; Coles 2001).

## Formula

Choose a threshold \(u\), the `threshold` empirical quantile of the calibration scores (default
0.9). Let \(N_u\) be the number of scores above \(u\), out of \(n\). Fit a GPD with shape ξ and scale
σ to the exceedances \(S_i-u>0\). Then for \(s>u\),

\[
P(S>s)\approx\frac{N_u}{n}\Big(1+\xi\frac{s-u}{\sigma}\Big)^{-1/\xi}.
\]

Setting this equal to α and solving gives

\[
\hat q=u+\frac{\sigma}{\xi}\Big[\Big(\frac{n\alpha}{N_u}\Big)^{-\xi}-1\Big]\qquad(\xi\neq0),\qquad
\hat q=u-\sigma\log\frac{n\alpha}{N_u}\qquad(\xi=0).
\]

The interval is \(\hat\mu(x)\pm\hat q\), symmetric because the score is \(|y-\hat\mu|\). Coverage is
therefore evaluated **two-sided**.

## Fallbacks and guarantee

- If \(\alpha\ge N_u/n\), the target quantile is below the threshold. The ordinary conformal quantile
  is then used. `gpd_tail_quantile(model.calib_scores_, alpha)` returns the fitted
  `u, xi, sigma, n_exceed` and `method` (`"gpd"` or `"conformal"`), so you can inspect which one applied.
- If there are fewer than `min_exceedances` (default 10) exceedances, the result also falls back to
  the conformal quantile.

**There is no finite-sample guarantee.** The result is a semi-parametric estimate that is valid
asymptotically if the GPD tail model holds. Treat it as an extrapolation, and compare its coverage
on held-out data.

!!! danger "v1.2 notebook error"
    The old code used \(u+\frac{\sigma}{\xi}\big((n/(n\alpha))^{\xi}-1\big)\). This drops the factor
    \(N_u/n\) and gave interval widths up to \(1.8\times10^{6}\) (audit NX-10).

## Worked example

Take \(n=200\) calibration scores. The 0.9 quantile is \(u=6.0\), so \(N_u=20\) scores exceed it.
The GPD fit to the 20 exceedances gives \(\xi=0.1\) and \(\sigma=2.0\).

**α = 0.01.** \(n\alpha/N_u=2/20=0.1\) and \(0.1^{-0.1}=1.259\):

\[
\hat q=6.0+\frac{2.0}{0.1}\,(1.259-1)=6.0+5.18=11.18 .
\]

The ordinary conformal quantile would be the \(\lceil201\times0.99\rceil=199\)th of 200 scores,
the second largest. That rests on just two points, so it is very noisy.

**α = 0.002.** Now \(k=\lceil201\times0.998\rceil=201>200\), so the conformal quantile is
\(+\infty\). The GPD still extrapolates: \(0.4/20=0.02\), \(0.02^{-0.1}=1.479\), and
\(\hat q=6.0+20\times0.479=15.58\).

**ξ = 0 (exponential tail).** At α = 0.01, \(\hat q=6.0-2.0\log0.1=6.0+4.61=10.61\).

**Fallback.** At α = 0.2, \(\alpha\ge N_u/n=0.1\), so the target lies below \(u\) and the ordinary
conformal quantile is used.
