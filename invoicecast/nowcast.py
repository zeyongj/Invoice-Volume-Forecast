"""Delay-aware nowcasting of right-truncated monthly counts.

Documents for a month keep arriving for weeks after the month ends, so the
latest months are incomplete when the data are pulled.  Dropping them (the
usual fix) throws away the most informative observations; using them as-is
biases every model downward.  This module estimates each incomplete month's
final value from the upload (reporting) triangle, with uncertainty.

Two estimators are provided:

* :class:`ChainLadderNowcaster` - non-parametric development factors on a lag
  grid (the actuarial chain-ladder), with a month-level bootstrap for
  uncertainty.  Needs itemised upload batches.
* :class:`ParametricNowcaster` - a logistic completion curve fitted to the
  same paths; useful when the triangle is very sparse.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def cumulative_paths(observed: pd.Series, batches: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Rebuild each month's cumulative count as a function of days after month end.

    The count visible on ``as_of`` is walked backwards through the itemised
    batches.  Uploads are assumed uniform within a batch window, so the path is
    piecewise linear between the recorded dates.  Returns ``month, lag, cum``.
    """
    out = []
    for m, total in observed.items():
        me = m.end_time.normalize()
        g = batches[batches["month"] == m] if len(batches) else batches
        g = g.groupby(["upload_start", "upload_end"], as_index=False)["invoices"].sum()
        g = g.sort_values("upload_end", ascending=False)
        cum = float(total)
        pts = [((as_of - me).days, cum)]
        for _, w in g.iterrows():
            pts.append(((w["upload_end"] - me).days, cum))
            cum -= float(w["invoices"])
            pts.append(((w["upload_start"] - me).days, cum))
        p = pd.DataFrame(pts, columns=["lag", "cum"]).drop_duplicates("lag", keep="last")
        p = p.sort_values("lag")
        p["month"] = m
        out.append(p)
    return pd.concat(out, ignore_index=True)[["month", "lag", "cum"]]


def _interp(path: pd.DataFrame, lag: float) -> float:
    if path.empty or lag < path["lag"].min() or lag > path["lag"].max():
        return np.nan
    return float(np.interp(lag, path["lag"].values, path["cum"].values))


@dataclass
class NowcastResult:
    table: pd.DataFrame                 # per month: observed, lag, nowcast, lo, hi, completeness
    samples: pd.DataFrame | None = None  # bootstrap draws of the final value (months x draws)

    @property
    def point(self) -> pd.Series:
        return self.table["nowcast"]


@dataclass
class ChainLadderNowcaster:
    """Chain-ladder nowcaster on a grid of days after month end.

    Parameters
    ----------
    lag_grid : increasing lags (days after month end) at which development
        factors are estimated.  The last value is the maturity horizon: a month
        observed at or beyond it is treated as complete.
    n_boot : number of month-level bootstrap replicates for uncertainty.
    """

    lag_grid: tuple = (-30, -21, -14, -7, 0, 7, 14, 21, 28, 35, 45, 60, 90)
    n_boot: int = 500
    level: float = 0.95
    seed: int = 0
    factors_: pd.DataFrame = field(default=None, init=False)

    def _grid_matrix(self, paths: dict, months: list) -> np.ndarray:
        """Cumulative count of each month interpolated at every grid lag (NaN if unobserved)."""
        return np.array([[_interp(paths[m], g) for g in self.lag_grid] for m in months], dtype=float)

    @staticmethod
    def _factors_from(M: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """Pooled development factors from a (months x lags) matrix; ``w`` = bootstrap counts."""
        a, b = M[:, :-1], M[:, 1:]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
        if w is None:
            w = np.ones(M.shape[0])
        W = ok * w[:, None]
        num = np.nansum(np.where(ok, b, 0) * W, axis=0)
        den = np.nansum(np.where(ok, a, 0) * W, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    def _ultimate(self, obs: float, lag: int, fs: list) -> float:
        grid = np.asarray(self.lag_grid)
        if lag >= grid[-1]:
            return obs
        F = 1.0
        # partial step from the current lag to the next grid point
        k = int(np.searchsorted(grid, lag, side="right"))
        if k == 0:  # before the first grid point: extrapolate with the first factor
            k = 1
        for j in range(k - 1, len(fs)):
            f = fs[j]
            if not np.isfinite(f):
                f = 1.0  # no reference data: assume no further development
            if j == k - 1 and lag > grid[j]:
                # geometric interpolation inside the interval
                frac = (grid[j + 1] - lag) / (grid[j + 1] - grid[j])
                f = f ** frac
            F *= f
        return obs * F

    def fit_predict(self, observed: pd.Series, batches: pd.DataFrame, as_of: pd.Timestamp) -> NowcastResult:
        cp = cumulative_paths(observed, batches, as_of)
        paths = {m: g for m, g in cp.groupby("month")}
        months = list(observed.index)
        M = self._grid_matrix(paths, months)
        fs = self._factors_from(M)
        self.factors_ = pd.DataFrame({"from": self.lag_grid[:-1], "to": self.lag_grid[1:], "factor": fs})
        rng = np.random.default_rng(self.seed)
        n = len(months)
        boot_w = rng.multinomial(n, np.ones(n) / n, size=self.n_boot)
        boots = [self._factors_from(M, w) for w in boot_w]
        # predictive draws: one reference month's own development ratios (keeps the
        # within-month correlation of fast/slow uploads); pooled bootstrap factors
        # fill the intervals that month does not cover.
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.where((M[:, :-1] > 0) & np.isfinite(M[:, 1:]), M[:, 1:] / M[:, :-1], np.nan)
        has_ref = np.where(np.isfinite(R).sum(axis=1) > 0)[0]
        ref_pick = rng.choice(has_ref, size=self.n_boot) if len(has_ref) else np.full(self.n_boot, -1)
        pred = []
        for k, f in enumerate(boots):
            f = f.copy()
            if ref_pick[k] >= 0:
                own = R[ref_pick[k]]
                f = np.where(np.isfinite(own), own, f)
            pred.append(f)
        a = (1 - self.level) / 2
        rows, draws = [], []
        for i, (m, obs) in enumerate(observed.items()):
            L = (as_of - m.end_time.normalize()).days
            if L >= self.lag_grid[-1]:
                rows.append((m, obs, L, obs, obs, obs))
                draws.append(np.full(self.n_boot, obs))
                continue
            loo = np.ones(n)
            loo[i] = 0
            point = self._ultimate(obs, L, self._factors_from(M, loo))
            ult = np.array([self._ultimate(obs, L, f) for f in pred])
            ult = obs + rng.poisson(np.maximum(ult - obs, 0))
            rows.append((m, obs, L, point, np.quantile(ult, a), np.quantile(ult, 1 - a)))
            draws.append(ult)
        t = pd.DataFrame(rows, columns=["month", "observed", "lag", "nowcast", "lo", "hi"]).set_index("month")
        t["completeness"] = t["observed"] / t["nowcast"]
        # honest predictive spread: leave-one-month-out errors of the nowcast itself
        t["log_sd_boot"] = [np.std(np.log(np.maximum(d, 1.0))) for d in draws]
        t["log_sd_loo"] = [self._loo_sd(M, int(L)) if L < self.lag_grid[-1] else 0.0 for L in t["lag"]]
        t["log_sd"] = np.sqrt(np.nanmax(np.c_[t["log_sd_boot"] ** 2, t["log_sd_loo"].fillna(0) ** 2], axis=1))
        return NowcastResult(t, pd.DataFrame(np.vstack(draws), index=t.index))

    def _loo_sd(self, M: np.ndarray, lag: int) -> float:
        """RMS log error of nowcasting each complete reference month from ``lag`` days,
        with that month left out of the development factors (jackknife predictive error)."""
        grid = np.asarray(self.lag_grid, float)
        errs = []
        for i in range(M.shape[0]):
            row = M[i]
            fin = row[-1]
            if not np.isfinite(fin) or fin <= 0:
                continue
            ok = np.isfinite(row)
            if not ok.any() or grid[ok].min() > lag:
                continue
            c_lag = float(np.interp(lag, grid[ok], row[ok]))
            if c_lag <= 0:
                continue
            w = np.ones(M.shape[0])
            w[i] = 0
            pred = self._ultimate(c_lag, lag, self._factors_from(M, w))
            errs.append(np.log(fin / pred))
        if len(errs) < 2:
            return np.nan
        n = len(errs)
        return float(np.sqrt(np.mean(np.square(errs)) * (n + 1) / n))


@dataclass
class ParametricNowcaster:
    """Logistic completion curve F(d) fitted by least squares on logit scale.

    Use when the triangle is too sparse for chain-ladder.  ``mu``/``scale`` can
    also be given directly (e.g. from a delay model estimated elsewhere).
    """

    mu: float | None = None
    scale: float | None = None
    maturity: int = 60

    def fit(self, observed: pd.Series, batches: pd.DataFrame, as_of: pd.Timestamp):
        cp = cumulative_paths(observed, batches, as_of)
        xs, ys = [], []
        for m, g in cp.groupby("month"):
            fin = g["cum"].max()
            if g["lag"].max() < self.maturity or fin <= 0:
                continue
            share = (g["cum"] / fin).clip(1e-3, 1 - 1e-3)
            keep = (share > 0.02) & (share < 0.98)
            xs.extend(g.loc[keep, "lag"])
            ys.extend(np.log(share[keep] / (1 - share[keep])))
        if len(xs) >= 3:
            b, a = np.polyfit(xs, ys, 1)
            self.scale, self.mu = 1.0 / b, -a / b
        return self

    def predict(self, observed: pd.Series, as_of: pd.Timestamp) -> pd.Series:
        lag = np.array([(as_of - m.end_time.normalize()).days for m in observed.index])
        F = 1.0 / (1.0 + np.exp(-(lag - self.mu) / self.scale))
        F = np.where(lag >= self.maturity, 1.0, np.clip(F, 0.05, 1.0))
        return pd.Series(observed.values / F, index=observed.index)
