# mypy: ignore-errors
"""CARD (Han, Zheng & Zhou, NeurIPS 2022) as used by notebook 4 (v2.0), ported verbatim.

``CARDRegressor(base_model, ...).fit(X, y)``; ``.predict(X) -> (mean, std)``
over ``n_samples`` draws from the reverse diffusion guided by ``base_model``.
Needs ``torch``.
"""
# ruff: noqa
from __future__ import annotations

import numpy as np
import torch

# FIX C1: CARD (Han, Zheng & Zhou, NeurIPS 2022) following the official code,
# github.com/XzwHan/CARD (regression/: diffusion_utils.py, model.py, card_regression.py,
# configs/uci_*.yml). Same class name and API as before: CARDRegressor(base_model, ...),
# .fit(X, y), .predict(X) -> (mean, std).
# Was: the network only saw [X, t] and predicted pure noise (it never saw the noisy target or the
# guide's prediction), there was no noise schedule and only one sampling step, so the output was
# base_pred + N(0, 1) noise for every dataset.
import copy


class _ConditionalLinear(torch.nn.Module):
    # official model.ConditionalLinear: linear layer scaled by a learned per-timestep embedding
    def __init__(self, num_in, num_out, n_steps):
        super().__init__()
        self.num_out = num_out
        self.lin = torch.nn.Linear(num_in, num_out)
        self.embed = torch.nn.Embedding(n_steps, num_out)
        self.embed.weight.data.uniform_()

    def forward(self, x, t):
        return self.embed(t).view(-1, self.num_out) * self.lin(x)


class _ConditionalGuidedModel(torch.nn.Module):
    # official model.ConditionalGuidedModel with cat_x=True, cat_y_pred=True: eps_theta(x, y_t, y_0_hat, t)
    def __init__(self, x_dim, hidden_dim, n_steps):
        super().__init__()
        self.lin1 = _ConditionalLinear(x_dim + 2, hidden_dim, n_steps)
        self.lin2 = _ConditionalLinear(hidden_dim, hidden_dim, n_steps)
        self.lin3 = _ConditionalLinear(hidden_dim, hidden_dim, n_steps)
        self.lin4 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, y_t, y_0_hat, t):
        h = torch.cat((y_t, y_0_hat, x), dim=1)
        h = torch.nn.functional.softplus(self.lin1(h, t))
        h = torch.nn.functional.softplus(self.lin2(h, t))
        h = torch.nn.functional.softplus(self.lin3(h, t))
        return self.lin4(h)


class CARDRegressor:
    def __init__(
        self,
        base_model,
        hidden_dim=128,
        T=1000,            # official configs/uci_*.yml: diffusion.timesteps
        lr=1e-3,           # official optim.lr
        epochs=5000,       # official training.n_epochs
        n_samples=1000,    # official testing.n_z_samples
        device="cpu",
        batch_size=32,     # official training.batch_size
        beta_start=1e-4,   # official linear beta schedule
        beta_end=0.02,
        ema_rate=0.9999,   # official model.ema_rate (EMA weights are used for sampling)
        ema_warmup=True,   # EMA decay min(ema_rate, (1+k)/(10+k)); see note in fit()
        seed=42,
    ):
        self.base_model = base_model
        self.hidden_dim = hidden_dim
        self.T = T
        self.lr = lr
        self.epochs = epochs
        self.n_samples = n_samples
        self.device = device
        self.batch_size = batch_size
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.ema_rate = ema_rate
        self.ema_warmup = ema_warmup
        self.seed = seed
        self.mlp = None

    # ---- helpers -------------------------------------------------------------
    def _guide(self, X):
        # pre-trained guidance model f_phi(x), in normalized target units
        p = self.base_model.predict(X)
        if torch.is_tensor(p):
            p = p.detach().cpu().numpy()
        p = np.asarray(p, dtype=np.float64).ravel()
        return (p - self.y_mean_) / self.y_std_

    def _schedule(self):
        betas = torch.linspace(self.beta_start, self.beta_end, self.T)   # make_beta_schedule("linear")
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.alphas = alphas
        self.alphas_bar_sqrt = torch.sqrt(alphas_cumprod)
        self.one_minus_alphas_bar_sqrt = torch.sqrt(1.0 - alphas_cumprod)

    # ---- training: noise-estimation loss (card_regression.py) -----------------
    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-12)   # normalize_y: True
        y_n = (y - self.y_mean_) / self.y_std_
        y0_hat = self._guide(X)
        self._schedule()

        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_t0 = torch.tensor(y_n, dtype=torch.float32, device=self.device).view(-1, 1)
        g_t0 = torch.tensor(y0_hat, dtype=torch.float32, device=self.device).view(-1, 1)
        abs_ = self.alphas_bar_sqrt.to(self.device)
        omabs = self.one_minus_alphas_bar_sqrt.to(self.device)

        self.mlp = _ConditionalGuidedModel(X.shape[1], self.hidden_dim, self.T + 1).to(self.device)
        optimizer = torch.optim.Adam(self.mlp.parameters(), lr=self.lr)
        ema = {k: v.detach().clone() for k, v in self.mlp.state_dict().items()}

        n = len(X_t)
        step = 0
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = torch.as_tensor(perm[start:start + self.batch_size], device=self.device)
                xb, yb, gb = X_t[idx], y_t0[idx], g_t0[idx]
                m = len(idx)
                # antithetic sampling of timesteps
                t = torch.randint(0, self.T, (m // 2 + 1,), device=self.device)
                t = torch.cat([t, self.T - 1 - t], dim=0)[:m]
                e = torch.randn_like(yb)
                # q_sample: y_t = sqrt(abar_t) y_0 + (1 - sqrt(abar_t)) y_0_hat + sqrt(1 - abar_t) e
                a_t = abs_[t].view(-1, 1)
                y_tb = a_t * yb + (1.0 - a_t) * gb + omabs[t].view(-1, 1) * e
                loss = (e - self.mlp(xb, y_tb, gb, t)).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # EMA of the weights (official: ema_rate 0.9999). With warm-up, the decay grows from 0
                # towards ema_rate as training proceeds, so the averaged weights never stay dominated
                # by the random initial weights when the number of updates is small (generic for any
                # dataset size; with 100k+ updates it is the same as the official EMA).
                step += 1
                decay = min(self.ema_rate, (1.0 + step) / (10.0 + step)) if self.ema_warmup else self.ema_rate
                with torch.no_grad():
                    for k, v in self.mlp.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(decay).add_(v, alpha=1.0 - decay)
        self.mlp_ema_ = copy.deepcopy(self.mlp)
        self.mlp_ema_.load_state_dict(ema)
        return self

    # ---- sampling: p_sample_loop (diffusion_utils.py) -------------------------
    @torch.no_grad()
    def sample(self, X):
        X = np.asarray(X, dtype=np.float64)
        model = self.mlp_ema_
        n = len(X)
        S = self.n_samples
        x = torch.tensor(X, dtype=torch.float32, device=self.device).repeat_interleave(S, dim=0)
        g = torch.tensor(self._guide(X), dtype=torch.float32, device=self.device).view(-1, 1).repeat_interleave(S, dim=0)
        alphas = self.alphas.to(self.device)
        omabs = self.one_minus_alphas_bar_sqrt.to(self.device)
        y = g + torch.randn_like(g)                     # y_T ~ N(y_0_hat, I)
        for t in reversed(range(1, self.T)):            # t = T-1 ... 1  -> y_{t-1}
            tt = torch.full((len(y),), t, dtype=torch.long, device=self.device)
            alpha_t = alphas[t]
            s1m_t, s1m_tm1 = omabs[t], omabs[t - 1]
            sab_t = (1 - s1m_t ** 2).sqrt()
            sab_tm1 = (1 - s1m_tm1 ** 2).sqrt()
            gamma_0 = (1 - alpha_t) * sab_tm1 / (s1m_t ** 2)
            gamma_1 = (s1m_tm1 ** 2) * alpha_t.sqrt() / (s1m_t ** 2)
            gamma_2 = 1 + (sab_t - 1) * (alpha_t.sqrt() + sab_tm1) / (s1m_t ** 2)
            eps = model(x, y, g, tt)
            y0_reparam = (y - (1 - sab_t) * g - eps * s1m_t) / sab_t
            y_mean = gamma_0 * y0_reparam + gamma_1 * y + gamma_2 * g
            beta_t_hat = (s1m_tm1 ** 2) / (s1m_t ** 2) * (1 - alpha_t)
            y = y_mean + beta_t_hat.sqrt() * torch.randn_like(y)
        # final step t = 1 -> 0 (p_sample_t_1to0)
        tt = torch.zeros(len(y), dtype=torch.long, device=self.device)
        s1m_0 = omabs[0]
        sab_0 = (1 - s1m_0 ** 2).sqrt()
        eps = model(x, y, g, tt)
        y0 = (y - (1 - sab_0) * g - eps * s1m_0) / sab_0
        y0 = y0.view(n, S).cpu().numpy().astype(np.float64)
        return y0 * self.y_std_ + self.y_mean_          # back to original target units

    def predict(self, X):
        samples = self.sample(X)
        return samples.mean(axis=1), samples.std(axis=1)

