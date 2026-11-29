# mypy: ignore-errors
"""Algorithms of notebook 6 (Conformal Predictions (NEXCP, Adaptive CP, MFCS)), v2.0.

Ported verbatim from the notebook's helper cell (FIX N1-N9) so that reguq gives
the same intervals as the notebook. Sources: NexCP (Barber, Candes, Ramdas &
Tibshirani 2023), J+aB (Kim, Xu & Barber 2020), SF-OGD and SAOCP (Bhatnagar et
al. 2023, salesforce/online_conformal), FACI (Gibbs & Candes 2024), ACI (Gibbs &
Candes 2021), Extreme CP (Pasche, Lam & Engelke 2025, ExtremeConformal).
"""
# ruff: noqa  (verbatim notebook-6 cell: kept byte-for-byte, not linted)

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import logging

from scipy.special import logsumexp
from scipy.stats import genpareto
from sklearn.model_selection import KFold

# FIX N1-N9: helpers for the corrected NEXCP / online CP / COP / Extreme CP methods.
# Sources (see REFERENCES.md):
#   NexCP  - Barber, Candes, Ramdas & Tibshirani (2023), "Conformal prediction beyond exchangeability",
#            eq. (10)-(11) weighted split, eq. (12) weighted full, eq. (33) weighted jackknife+ / CV+.
#   J+aB   - Kim, Xu & Barber (2020), "Predictive inference is free with the jackknife+-after-bootstrap".
#   SF-OGD, SAOCP - Bhatnagar et al. (2023), ported line by line from the authors' code
#            github.com/salesforce/online_conformal (ogd.py, saocp.py).
#   FACI   - Gibbs & Candes (2024), ported from the same repo (faci.py); ACI - Gibbs & Candes (2021).
#   Extreme CP - Pasche, Lam & Engelke (2025), official R package ExtremeConformal (GPD_quantiles,
#            conformalize_GPD_max).

ALPHA = 0.1
# FIX B16: NexCP-Full on/off. True = run it (default). False = skip it when it is out of compute: its
# rows then show NaN and the note 'not run: out of compute'. No other method is affected.
RUN_NEXCP_FULL = True
# Workers for NexCP-Full test points (the notebook used up to 2). Each point is independent, so the
# result is the same for any number of workers.
N_JOBS_FULL = 2
log = logging.getLogger(__name__)


# ---------------------------------------------------------------- N1: out-of-fold residuals
def _oof_fold_predictions(model_class, params, X_train, y_train, X_test, n_folds=5, seed=123):
    """Out-of-fold absolute residuals for every training row (each row scored by a model that never
    saw it), plus the fold models' predictions on X_test.
    Returns R (n,), mu_rows (n, n_test) = prediction at each test x of the fold model that left row i
    out, and fold_preds (K, n_test)."""
    X = np.asarray(X_train)
    y = np.asarray(y_train).ravel()
    Xt = np.asarray(X_test)
    R = np.zeros(len(y))
    mu_rows = np.zeros((len(y), len(Xt)))
    fold_preds = []
    for tr, cal in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X):
        m = model_class(**params)
        m.fit(X[tr], y[tr])
        R[cal] = np.abs(y[cal] - np.asarray(m.predict(X[cal])).ravel())
        p = np.asarray(m.predict(Xt)).ravel()
        mu_rows[cal] = p[None, :]
        fold_preds.append(p)
    return R, mu_rows, np.asarray(fold_preds)


def _jab_oob(model_class, params, X_train, y_train, X_test, n_bootstrap, seed=123):
    """Jackknife+-after-bootstrap: each training row is scored only by the bootstrap models whose
    sample did NOT contain it (out-of-bag). Rows that were in every bootstrap sample are dropped."""
    X = np.asarray(X_train)
    y = np.asarray(y_train).ravel()
    Xt = np.asarray(X_test)
    n = len(y)
    rng = np.random.default_rng(seed)
    in_bag = np.zeros((n_bootstrap, n), dtype=bool)
    P_tr = np.zeros((n_bootstrap, n))
    P_te = np.zeros((n_bootstrap, len(Xt)))
    for b in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        in_bag[b, idx] = True
        m = model_class(**params)
        m.fit(X[idx], y[idx])
        P_tr[b] = np.asarray(m.predict(X)).ravel()
        P_te[b] = np.asarray(m.predict(Xt)).ravel()
    oob = ~in_bag
    has = oob.any(axis=0)
    cnt = np.maximum(oob.sum(axis=0), 1)
    mu_tr = (P_tr * oob).sum(axis=0) / cnt
    R = np.abs(y - mu_tr)
    mu_rows = (oob.T.astype(float) @ P_te) / cnt[:, None]
    return R[has], mu_rows[has], P_te.mean(axis=0), has


# ---------------------------------------------------------------- N2: NexCP weighted quantile
def weighted_quantile(values, weights, q):
    """NexCP eq. (10)-(11): Q_q( sum_i w~_i delta_{R_i} + w~_{n+1} delta_{+inf} ),
    w~_i = w_i / (w_1+...+w_n+1). Returns the smallest value whose cumulative normalised weight reaches q
    (a step quantile, no interpolation), or +inf when the test point's own mass is needed.
    With all weights 1 this is the usual split-conformal ceil((n+1)(1-alpha))-th smallest residual.
    Was: normalised by w_1+...+w_n only (no test-point mass) and interpolated with np.interp."""
    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    k = np.searchsorted(cum, q - 1e-12, side="left")
    return np.inf if k >= len(v) else float(v[k])


CAP_NOTE = "interval capped: weighted quantile reached +inf (set to the largest calibration error)"


def _cap_q(q, R):
    if np.isfinite(q):
        return q, ""
    return float(np.max(R)), CAP_NOTE


def _jackknife_plus(mu_rows, R, w, alpha):
    """Weighted jackknife+ / CV+ (NexCP eq. 33): for each test point,
    lower = Q_alpha( sum w~_i delta_{mu_-i(x) - R_i} + w~_{n+1} delta_{-inf} ),
    upper = Q_{1-alpha}( sum w~_i delta_{mu_-i(x) + R_i} + w~_{n+1} delta_{+inf} ).
    Infinite bounds are capped at mu +/- max(R) and counted."""
    lo, hi, n_cap = [], [], 0
    for j in range(mu_rows.shape[1]):
        mu = mu_rows[:, j]
        l = -weighted_quantile(-(mu - R), w, 1 - alpha)
        h = weighted_quantile(mu + R, w, 1 - alpha)
        if not (np.isfinite(l) and np.isfinite(h)):
            n_cap += 1
            l = l if np.isfinite(l) else float(np.mean(mu) - np.max(R))
            h = h if np.isfinite(h) else float(np.mean(mu) + np.max(R))
        lo.append(l)
        hi.append(h)
    return np.asarray(lo), np.asarray(hi), n_cap


def _cap_count_note(n_cap, n):
    return "" if n_cap == 0 else f"{n_cap} of {n} intervals capped: weighted quantile reached +inf"


# ---------------------------------------------------------------- N3: NexCP full conformal (eq. 12)
def _nexcp_full_point(model_class, params, X, y, x_new, grid, wt, alpha):
    """FIX B15: edge scan for one test point. Only the smallest and the largest kept y set the interval,
    so scan up from the bottom of the grid to the first kept y, then down from the top to the first kept y.
    Same keep rule and same [lo, hi] as checking every grid value; points in the middle are skipped."""
    X_aug = np.vstack([X, x_new])

    def kept(yc):
        y_aug = np.append(y, yc)
        m = model_class(**params)
        m.fit(X_aug, y_aug)
        r = np.abs(y_aug - np.asarray(m.predict(X_aug)).ravel())
        return wt[r[:-1] < r[-1]].sum() < 1 - alpha

    lo_i = next((k for k in range(len(grid)) if kept(grid[k])), None)
    if lo_i is None:
        return None, None
    hi_i = next((k for k in range(len(grid) - 1, lo_i, -1) if kept(grid[k])), lo_i)
    return lo_i, hi_i


def _nexcp_full(model_class, params, X_train, y_train, X_test, yhat_test, w, alpha, half_range,
                grid_size=50, label=""):
    """For each test x and each candidate y on a grid of `grid_size` values (prediction +/- half_range):
    refit on train + (x, y), compute all residuals R^y, and keep y if the test residual is not above
    the weighted (1-alpha) quantile of { R^y_i (weight w~_i), R^y_{n+1} (weight w~_{n+1}) }.
    The interval is [smallest kept y, largest kept y].
    FIX B15 (speed only, same result): edge scan per test point, test points split over 2 workers."""
    if not RUN_NEXCP_FULL:  # FIX B16
        log.info(f"  NexCP-Full {label}: not run, out of compute (RUN_NEXCP_FULL = False)")
        nan = np.full(len(X_test), np.nan)
        return nan, nan.copy(), "not run: out of compute"
    X = np.asarray(X_train)
    y = np.asarray(y_train).ravel()
    Xt = np.asarray(X_test)
    wt = np.asarray(w, dtype=float) / (np.sum(w) + 1.0)
    grids = [np.linspace(yhat_test[j] - half_range, yhat_test[j] + half_range, grid_size) for j in range(len(Xt))]
    t0 = time.time()
    args = [(model_class, params, X, y, Xt[j:j + 1], grids[j], wt, alpha) for j in range(len(Xt))]
    # 2 workers help most models, but a model that already uses every core (e.g. LightGBM) can get much
    # slower when two copies run at once. So: time a few points one at a time, a few with 2 workers, and
    # use the faster way for the rest. The result per point is the same either way.
    res = [None] * len(Xt)

    def run_seq(idx):
        for k in idx:
            res[k] = _nexcp_full_point(*args[k])

    def run_par(idx):
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend="loky", inner_max_num_threads=2):
            out = Parallel(n_jobs=N_JOBS_FULL, batch_size=1, verbose=0)(delayed(_nexcp_full_point)(*args[k]) for k in idx)
        for k, r in zip(idx, out):
            res[k] = r

    n_seq, n_par = 3, 6
    how = "1 worker"
    if len(Xt) >= 2 * (n_seq + n_par):
        t1 = time.time(); run_seq(range(n_seq)); t_seq = (time.time() - t1) / n_seq
        try:
            t1 = time.time(); run_par(range(n_seq, n_seq + n_par)); t_par = (time.time() - t1) / n_par
        except Exception as e:  # e.g. a model class that cannot be sent to a worker process
            log.info(f"  NexCP-Full {label}: 2 workers failed ({type(e).__name__}: {e}); using 1")
            run_seq(range(n_seq, n_seq + n_par)); t_par = float("inf")
        rest = range(n_seq + n_par, len(Xt))
        log.info(f"  NexCP-Full {label}: {t_seq:.1f} s/point with 1 worker, {t_par:.1f} s/point with 2")
        if t_par < 0.85 * t_seq:
            run_par(rest); how = "2 workers"
        else:
            run_seq(rest)
    else:
        run_seq(range(len(Xt)))
    log.info(f"  NexCP-Full {label}: {len(Xt)} test points, {(time.time() - t0) / 60:.1f} min ({how})")
    lo, hi, n_edge, n_empty = [], [], 0, 0
    for j, (lo_i, hi_i) in enumerate(res):
        if lo_i is None:
            lo.append(yhat_test[j])
            hi.append(yhat_test[j])
            n_empty += 1
        else:
            lo.append(grids[j][lo_i])
            hi.append(grids[j][hi_i])
            n_edge += int(lo_i == 0 or hi_i == grid_size - 1)
    notes = []
    if n_edge:
        notes.append(f"{n_edge} of {len(Xt)} intervals reach the edge of the y-grid (true interval may be wider)")
    if n_empty:
        notes.append(f"{n_empty} empty sets (set to the point prediction)")
    return np.asarray(lo), np.asarray(hi), "; ".join(notes)


# ---------------------------------------------------------------- N4/N6: SF-OGD and SAOCP (salesforce/online_conformal)
def _pinball(y, yhat, q):
    return np.maximum(q * (y - yhat), (1 - q) * (yhat - y))


def _pinball_grad(y, yhat, q):
    return -q * (y > yhat) + (1 - q) * (y < yhat)


def _sf_ogd(calib, stream, alpha):
    """Scale-free OGD on the pinball loss (ogd.py ScaleFreeOGD): warm-started on the calibration
    residuals, then for each test point the margin is OUTPUT first and updated after its error is seen."""
    coverage = 1 - alpha
    scale = float(np.max(np.abs(calib))) * np.sqrt(3) if len(calib) else 1.0
    state = {"delta": 0.0, "gn": 0.0}

    def update(s):
        g = _pinball_grad(abs(s), state["delta"], coverage)
        state["gn"] += g ** 2
        if state["gn"] != 0:
            state["delta"] = max(0.0, state["delta"] - scale / np.sqrt(3 * state["gn"]) * g)

    for s in calib:
        update(s)
    out = []
    for s in stream:
        out.append(state["delta"])
        update(s)
    return np.asarray(out)


class _SAOCPExpert:
    """saocp.py _OGD: scale-free OGD expert started at time t with lifetime g * 2^u."""

    def __init__(self, t, scale, alpha, yhat_0, g=8):
        self.scale = scale
        self.base_lr = scale / np.sqrt(3)
        self.alpha = alpha
        self.yhat = yhat_0
        self.grad_norm = 0
        u = 0
        while t % 2 == 0:
            t /= 2
            u += 1
        self.lifetime = g * 2 ** u
        self.z = 0
        self.wz = 0
        self.s_t = 0

    @property
    def expired(self):
        return self.s_t > self.lifetime

    def loss(self, y):
        return _pinball(y, self.yhat, 1 - self.alpha)

    @property
    def w(self):
        return 0 if self.s_t == 0 else self.z / self.s_t * (1 + self.wz)

    def update(self, y, meta_loss):
        w = self.w
        g = np.clip((meta_loss - self.loss(y)) / self.scale / max(self.alpha, 1 - self.alpha), -1 * (w > 0), 1)
        self.z += g
        self.wz += g * w
        self.s_t += 1
        grad = _pinball_grad(y, self.yhat, 1 - self.alpha)
        self.grad_norm += grad ** 2
        if self.grad_norm != 0:
            self.yhat = max(0, self.yhat - self.base_lr / np.sqrt(self.grad_norm) * grad)


def _saocp(calib, stream, alpha, lifetime=8):
    """saocp.py SAOCP (coin-betting combination of SF-OGD experts started at every step)."""
    coverage = 1 - alpha
    scale = float(np.max(np.abs(calib))) * np.sqrt(3) if len(calib) else 1.0
    experts = {}
    state = {"t": 1}

    def get_p():
        if not experts:
            return {}
        prior = {t: 1 / (t ** 2 * (1 + np.floor(np.log2(t)))) for t in experts}
        z = sum(prior.values())
        prior = {t: v / z for t, v in prior.items()}
        p = {t: prior[t] * max(0, e.w) for t, e in experts.items()}
        sp = sum(p.values())
        return {t: v / sp for t, v in p.items()} if sp > 0 else prior

    def predict():
        p = get_p()
        return sum(p[t] * e.yhat for t, e in experts.items())

    def update(s):
        s = abs(s)
        s_hat = predict()
        for t in [k for k, e in experts.items() if e.expired]:
            experts.pop(t)
        experts[state["t"]] = _SAOCPExpert(state["t"], scale, 1 - coverage, yhat_0=s_hat, g=lifetime)
        meta_loss = _pinball(s, predict(), coverage)
        for e in experts.values():
            e.update(s, meta_loss)
        state["t"] += 1

    for s in calib:
        update(s)
    out = []
    for s in stream:
        out.append(predict())
        update(s)
    return np.asarray(out)


# ---------------------------------------------------------------- N5: FACI (faci.py) and ACI
def _faci(calib, stream, alpha):
    """Fully Adaptive Conformal Inference: 8 ACI experts with step sizes 0.001 * 2^k, combined with
    exponential weights on the pinball loss (Gibbs & Candes 2024, Algorithm 1; defaults of faci.py)."""
    coverage = 1 - alpha
    gammas = np.asarray([0.001 * 2 ** k for k in range(8)])
    k = len(gammas)
    I = 100
    sigma = 1 / (2 * I)
    a = 1 - coverage
    denom = ((1 - a) ** 2 * a ** 3 + a ** 2 * (1 - a) ** 3) / 3
    eta = np.sqrt(3 / I) * np.sqrt((np.log(I * k) + 2) / denom)
    alphas = np.full(k, a)
    log_w = np.zeros(k)
    residuals = list(np.abs(calib))
    out = []
    for s in np.abs(stream):
        w = np.exp(log_w - logsumexp(log_w))
        a_t = float(np.dot(w, alphas))
        out.append(float(np.quantile(residuals, np.clip(1 - a_t, 0, 1), method="inverted_cdf")))
        if len(residuals) > math.floor(1 / (1 - coverage)):
            beta = np.mean(np.asarray(residuals) >= s)
            losses = _pinball(beta, alphas, 1 - coverage)
            wbar = log_w - eta * losses
            log_w = logsumexp([wbar, np.full(k, logsumexp(wbar))], b=[[1 - sigma], [sigma / k]], axis=0)
            log_w = log_w - logsumexp(log_w)
            err = alphas > beta
            alphas = np.clip(alphas + gammas * ((1 - coverage) - err), 0, 1)
        residuals.append(s)
    return np.asarray(out)


def _aci(calib, stream, alpha, gamma=0.005):
    """Adaptive Conformal Inference (Gibbs & Candes 2021): alpha_{t+1} = alpha_t + gamma (alpha - err_t).
    If alpha_t <= 0 the ACI set is the whole line; it is capped at the largest error seen and counted."""
    a_t = alpha
    residuals = list(np.abs(calib))
    out, n_cap = [], 0
    for s in np.abs(stream):
        level = 1 - a_t
        if level >= 1:
            q = float(np.max(residuals))
            n_cap += 1
        elif level <= 0:
            q = 0.0
        else:
            q = float(np.quantile(residuals, level, method="inverted_cdf"))
        out.append(q)
        a_t = a_t + gamma * (alpha - float(s > q))
        residuals.append(s)
    return np.asarray(out), n_cap


# ---------------------------------------------------------------- N9: Extreme CP (ExtremeConformal GPD_max)
def _gpd_quantile(p, p0, u, sigma, xi):
    """ExtremeConformal GPD_quantiles: q = u + (sigma/xi) [((1-p)/(1-p0))^(-xi) - 1]  (xi = 0: log form)."""
    if abs(xi) < 1e-12:
        return u + sigma * np.log((1 - p0) / (1 - p))
    return u + (sigma / xi) * (((1 - p) / (1 - p0)) ** (-xi) - 1)


def _conformalize_gpd_max(s_cal, coverage, threshold_lvls=None, min_obs_gpd=10):
    """ExtremeConformal conformalize_GPD_max: for each threshold level p0 (default 0.80..0.99, capped so
    at least `min_obs_gpd` scores lie above it) fit a GPD to the exceedances over u = quantile(p0),
    compute the extrapolated `coverage` quantile, and return the maximum over thresholds."""
    s_cal = np.asarray(s_cal, dtype=float).ravel()
    n = len(s_cal)
    lv = np.round(np.arange(0.80, 0.9901, 0.01), 2) if threshold_lvls is None else np.asarray(threshold_lvls, float)
    if min_obs_gpd > 0:
        lv = np.minimum(lv, 1 - min_obs_gpd / n)
    lv = np.unique(lv)
    rows = []
    for p0 in lv:
        u = float(np.quantile(s_cal, p0))
        exc = s_cal[s_cal > u] - u
        try:
            xi, _, sigma = genpareto.fit(exc, floc=0)
            dq = float(_gpd_quantile(coverage, p0, u, sigma, xi))
        except Exception:
            xi = sigma = dq = np.nan
        rows.append({"threshold_level": float(p0), "threshold_u": u, "n_exceedances": int(len(exc)),
                     "sigma": float(sigma), "xi": float(xi), "q_threshold": dq})
    table = pd.DataFrame(rows)
    finite = table["q_threshold"].replace([np.inf, -np.inf], np.nan).dropna()
    return (float(finite.max()) if len(finite) else np.nan), table
