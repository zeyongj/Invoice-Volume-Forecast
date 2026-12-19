"""SimPrior: a global forecaster pre-trained on synthetic series.

A short series cannot teach a model much, but we know a lot about *what such
series look like*: trends that grow and then flatten, mild seasonality,
business-day effects, persistent noise.  SimPrior encodes that knowledge by
simulating thousands of series from a broad prior over those features and
fitting one direct ridge regression per horizon that maps the last 24
(level-normalised) log observations to the log value ``h`` months ahead.  At
forecast time it needs no fitting on the target series at all, so it cannot
over-fit 30 points; it behaves like a small, domain-specific "foundation
model" for monthly operational counts.

The prior is deliberately broader than any single scenario we evaluate on
(AR noise, 1-3 harmonics, growth from -10% to +25%/yr, slowdowns and
speed-ups at any point).
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import DelayModel, SyntheticConfig, _bd_cached, simulate_final

W = 24          # input window (months)
H_MAX = 18      # longest horizon trained
VERSION = 3


def draw_prior_config(rng: np.random.Generator, seed: int, n_months: int) -> SyntheticConfig:
    return SyntheticConfig(
        start=f"{int(rng.integers(2005, 2030))}-{int(rng.integers(1, 13)):02d}",
        n_months=n_months,
        base_level=float(np.exp(rng.uniform(np.log(300), np.log(50000)))),
        growth_start=rng.uniform(-0.10, 0.25),
        growth_end=rng.uniform(-0.10, 0.20),
        break_frac=rng.uniform(0.2, 1.1),
        break_width=rng.uniform(0.5, 6.0),
        season_amp=rng.uniform(0.0, 0.10),
        bday_elasticity=rng.uniform(0.0, 1.0),
        noise_sd=rng.uniform(0.015, 0.08),
        noise_ar=rng.uniform(0.0, 0.6),
        harmonics=int(rng.integers(1, 4)),
        delay=DelayModel(),
        seed=seed,
    )


def _features(logy: np.ndarray, t: int, bd_hist: np.ndarray, bd_target: float, target_month: int):
    """Features at origin index ``t`` (inclusive) for one target."""
    win = logy[t - W + 1:t + 1]
    lvl = win[-12:].mean()
    x = win - lvl
    bdw = np.log(bd_hist[t - W + 1:t + 1])
    bd_rel = np.log(bd_target) - bdw[-12:].mean()
    return np.r_[x, bd_rel, np.sin(2 * np.pi * target_month / 12), np.cos(2 * np.pi * target_month / 12)], lvl


@dataclass
class SimPrior:
    n_series: int = 4000
    alpha: float = 3.0
    seed: int = 123_456
    coef_: dict = field(default_factory=dict)
    resid_sd_: dict = field(default_factory=dict)

    def fit(self):
        rng = np.random.default_rng(self.seed)
        X = {h: [] for h in range(1, H_MAX + 1)}
        Y = {h: [] for h in range(1, H_MAX + 1)}
        for i in range(self.n_series):
            L = int(rng.integers(W + 8, W + 48))
            cfg = draw_prior_config(rng, self.seed + i, L)
            y = simulate_final(cfg, rng)
            logy = np.log(y.values)
            bd = _bd_cached(y.index)
            months = y.index.month.values
            for t in range(W - 1, L - 1, 2):            # every other origin keeps the set small
                for h in range(1, min(H_MAX, L - 1 - t) + 1):
                    f, lvl = _features(logy, t, bd, bd[t + h], months[t + h])
                    X[h].append(f)
                    Y[h].append(logy[t + h] - lvl)
        for h in X:
            A, b = np.asarray(X[h]), np.asarray(Y[h])
            A1 = np.c_[np.ones(len(A)), A]
            P = np.eye(A1.shape[1]) * self.alpha
            P[0, 0] = 0.0
            beta = np.linalg.solve(A1.T @ A1 + P, A1.T @ b)
            self.coef_[h] = beta
            self.resid_sd_[h] = float(np.std(b - A1 @ beta))
        return self

    def forecast(self, y: pd.Series, h: int, bd: pd.Series | None = None) -> np.ndarray:
        if len(y) < W:
            raise ValueError("SimPrior needs at least 24 months")
        logy = np.log(y.values)
        idx_all = pd.period_range(y.index[0], periods=len(y) + h, freq="M")
        bd_all = bd.reindex(idx_all).values if bd is not None else _bd_cached(idx_all)
        t = len(y) - 1
        out = []
        for k in range(1, h + 1):
            hk = min(k, H_MAX)
            f, lvl = _features(logy, t, bd_all, bd_all[t + k], idx_all[t + k].month)
            out.append(np.exp(lvl + np.r_[1.0, f] @ self.coef_[hk]))
        return np.array(out)


_MODEL = {}


def cache_path() -> str:
    return os.environ.get("SIMPRIOR_CACHE",
                          os.path.join(os.path.expanduser("~"), ".cache", "invoicecast", f"simprior_v{VERSION}.pkl"))


def get_simprior() -> SimPrior:
    """Load the pre-trained model from the cache, or train it (about a minute) and cache it."""
    if "m" in _MODEL:
        return _MODEL["m"]
    p = cache_path()
    if os.path.exists(p):
        with open(p, "rb") as fh:
            m = pickle.load(fh)
    else:
        m = SimPrior().fit()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            pickle.dump(m, fh)
    _MODEL["m"] = m
    return m


def simprior(y, h, bd=None):
    """Forecaster interface used by ``models.BASE_MODELS``."""
    return get_simprior().forecast(y, h, bd)
