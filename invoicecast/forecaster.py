"""End-to-end forecaster: nowcast -> combine -> conformal intervals.

``DelayAwareForecaster`` is the method proposed in the paper (DACC: Delay-Aware
Conformal Combination).  ``SelectBestForecaster`` reproduces the common
practice it is compared with: drop immature months, back-test several models,
use the one with the lowest error.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .evaluation import rolling_origin
from .models import BASE_MODELS, COMBO_MEMBERS, per_business_day, safe_forecast

INCUMBENT_AVERAGE = ("ets_damped", "theta", "sarima", "loglinear")
from .nowcast import ChainLadderNowcaster


def mature_only(observed: pd.Series, as_of: pd.Timestamp, maturity_days: int = 60) -> pd.Series:
    lag = np.array([(as_of - m.end_time.normalize()).days for m in observed.index])
    return observed[lag >= maturity_days]


def _power_law_sigma(err: pd.DataFrame, h_max: int) -> np.ndarray:
    """RMS log error by horizon, smoothed as sigma_h = s1 * h^g (g clipped to [0, 1])."""
    r = err.groupby("h")["e"].apply(lambda e: np.sqrt(np.mean(e ** 2)))
    r = r[r > 0]
    if len(r) >= 2:
        g, a = np.polyfit(np.log(r.index.values.astype(float)), np.log(r.values), 1,
                          w=np.sqrt(err.groupby("h").size().reindex(r.index).values))
        g = float(np.clip(g, 0.0, 1.0))
        s1 = float(np.exp(a))
    elif len(r) == 1:
        g, s1 = 0.5, float(r.iloc[0])
    else:
        g, s1 = 0.5, 0.05
    return s1 * np.arange(1, h_max + 1) ** g


def conformal_quantiles(scores: np.ndarray, alpha: float, symmetric: bool = True) -> tuple[float, float]:
    """Finite-sample split-conformal quantiles of normalised scores.

    ``symmetric=True`` uses the absolute scores (standard split conformal), so the
    band always contains the point forecast; otherwise the two tails are taken
    from the signed scores separately (absorbs systematic bias).
    """
    if symmetric:
        a = np.sort(np.abs(np.asarray(scores, float)))
        n = len(a)
        if n == 0:
            return -1.96, 1.96
        k = int(np.ceil((n + 1) * (1 - alpha)))
        q = a[k - 1] if k <= n else a[-1] * 1.25
        return -float(q), float(q)
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        return -1.96, 1.96
    k_hi = int(np.ceil((n + 1) * (1 - alpha / 2)))
    k_lo = int(np.floor((n + 1) * (alpha / 2)))
    hi = s[min(k_hi, n) - 1] if k_hi <= n else s[-1] * 1.25
    lo = s[k_lo - 1] if k_lo >= 1 else s[0] * 1.25
    return float(lo), float(hi)


@dataclass
class DelayAwareForecaster:
    """Delay-Aware Conformal Combination (DACC).

    1. Incomplete recent months are *nowcast* from the upload triangle and the
       nowcast is fused with the model's own forecast by inverse-variance
       weighting (``nowcast="fused"``, default).  Ablations: chain-ladder
       nowcast alone (``"chainladder"``), drop the months (``"drop"``), or use
       them as they are (``"raw"``).
    2. Business days enter as a regressor (estimated elasticity) in the
       log-linear member (``bd_mode="regressor"``), or every member models
       volume per business day (``"rate"``), or they are ignored (``"none"``).
    3. Point forecast = equal-weight mean of a few diverse, damped models.
    4. Prediction intervals = conformal quantiles of horizon-normalised
       rolling-origin log errors of the combination itself.
    """

    members: tuple = COMBO_MEMBERS
    nowcast: str = "fused"
    bd_mode: str = "regressor"
    calib_origins: int = 8
    calib_h: int = 6
    alphas: tuple = (0.2, 0.05)
    maturity_days: int = 60
    combine: str = "mean"
    symmetric: bool = True
    bias_correct: bool = False
    nowcaster: ChainLadderNowcaster = field(default_factory=lambda: ChainLadderNowcaster(n_boot=300))

    def _models(self):
        ms = {k: BASE_MODELS[k] for k in self.members}
        if self.bd_mode == "rate":
            ms = {k: per_business_day(v) for k, v in ms.items()}
        return ms

    def _combine(self, fs: np.ndarray) -> np.ndarray:
        return np.median(fs, axis=0) if self.combine == "median" else fs.mean(axis=0)

    def prepare(self, observed: pd.Series, as_of: pd.Timestamp, batches: pd.DataFrame | None = None):
        """Training series according to the chosen treatment of incomplete months."""
        if self.nowcast == "drop":
            self.nowcast_table_ = None
            return mature_only(observed, as_of, self.maturity_days)
        if self.nowcast == "raw":
            self.nowcast_table_ = None
            return observed.copy()
        if self.nowcast == "chainladder":
            if batches is None or len(batches) == 0:
                raise ValueError("chain-ladder nowcasting needs upload batches")
            res = self.nowcaster.fit_predict(observed, batches, as_of)
            self.nowcast_table_ = res.table
            return res.point.rename("count")
        if callable(self.nowcast):  # e.g. a ParametricNowcaster.predict bound method
            self.nowcast_table_ = None
            return self.nowcast(observed, as_of)
        raise ValueError(self.nowcast)

    def _calibrate(self, y: pd.Series) -> pd.DataFrame:
        ms = self._models()
        first = max(len(y) - self.calib_origins, 18)
        bt = rolling_origin(y, ms, self.calib_h, first, self.bd_)
        comb = bt.groupby(["origin", "h"]).agg(
            actual=("actual", "first"),
            forecast=("forecast", lambda f: self._combine(f.values[None, :])[0])).reset_index()
        comb["e"] = np.log(comb["actual"]) - np.log(comb["forecast"])
        self.backtest_ = bt
        return comb

    def _point(self, y: pd.Series, h: int) -> tuple[np.ndarray, np.ndarray]:
        ms = self._models()
        fs = np.vstack([safe_forecast(m, y, h, self.bd_) for m in ms.values()])
        return self._combine(fs), fs

    def fit(self, observed: pd.Series, as_of: pd.Timestamp, batches: pd.DataFrame | None = None,
            bd: pd.Series | None = None):
        self.bd_ = None if self.bd_mode == "none" else bd
        if self.nowcast == "fused":
            # Precision-weighted fusion of the nowcast (from the upload triangle) and
            # the model's own forecast from mature months (a one-step Kalman-type update
            # on the log scale).  Months that are almost complete follow the nowcast;
            # months that have barely started lean on the forecast.
            y_m = mature_only(observed, as_of, self.maturity_days)
            res = self.nowcaster.fit_predict(observed, batches, as_of)
            imm = [m for m in observed.index if m not in y_m.index]
            self.calib_ = self._calibrate(y_m)
            if imm:
                k = int((imm[-1] - y_m.index[-1]).n)
                prior, _ = self._point(y_m, k)
                sig = _power_law_sigma(self.calib_, k)
                pos = [int((m - y_m.index[-1]).n) - 1 for m in imm]
                lp, vf = np.log(prior[pos]), sig[pos] ** 2
                ln = np.log(res.table.loc[imm, "nowcast"].values)
                vn = np.maximum(res.table.loc[imm, "log_sd"].values ** 2, 1e-6)
                wn = (1 / vn) / (1 / vn + 1 / vf)
                fused = np.exp(wn * ln + (1 - wn) * lp)
                tab = res.table.loc[imm].copy()
                tab["model_prior"], tab["weight_nowcast"], tab["fused"] = prior[pos], wn, fused
                self.nowcast_table_ = tab
                self.y_ = pd.concat([y_m, pd.Series(fused, index=pd.PeriodIndex(imm, freq="M"))]).rename("count")
            else:
                self.nowcast_table_ = None
                self.y_ = y_m
            return self
        self.y_ = self.prepare(observed, as_of, batches)
        self.calib_ = self._calibrate(self.y_)
        return self

    def predict(self, h: int) -> pd.DataFrame:
        ms = self._models()
        point, fs = self._point(self.y_, h)
        idx = pd.period_range(self.y_.index[-1] + 1, periods=h, freq="M")
        out = pd.DataFrame({"forecast": point}, index=idx)
        for k, name in enumerate(ms):
            out[f"m_{name}"] = fs[k]
        sig = _power_law_sigma(self.calib_, h)
        if len(self.calib_):
            sig_c = _power_law_sigma(self.calib_, int(self.calib_["h"].max()))
            scores = self.calib_["e"].values / sig_c[self.calib_["h"].values - 1]
        else:
            scores = np.array([])
        if self.bias_correct and len(scores) >= 5:
            # re-centre on the median normalised back-test error (systematic over/under-forecasting)
            b = float(np.median(scores))
            point = point * np.exp(b * sig)
            out["forecast"] = point
            scores = scores - b
        for a in self.alphas:
            lo, hi = conformal_quantiles(scores, a, self.symmetric)
            lvl = int(round(100 * (1 - a)))
            out[f"lo{lvl}"] = point * np.exp(lo * sig)
            out[f"hi{lvl}"] = point * np.exp(hi * sig)
        return out


@dataclass
class SelectBestForecaster:
    """Common practice: drop immature months, back-test, keep the best model.

    Rule (as in many spreadsheets/notebooks): the model with the lowest
    back-test MAPE, unless the plain average of ``INCUMBENT_AVERAGE`` is within
    ``tie_pp`` percentage points, in which case the average is used.
    """

    models: tuple = ("snaive", "seasonal_growth", "ets_damped", "theta", "sarima", "loglinear", "gbm")
    calib_origins: int = 8
    calib_h: int = 6
    maturity_days: int = 60
    tie_pp: float = 0.5
    nowcast: str = "drop"

    def fit(self, observed, as_of, batches=None, bd=None):
        if self.nowcast == "drop":
            self.y_ = mature_only(observed, as_of, self.maturity_days)
        else:
            self.y_ = DelayAwareForecaster(nowcast=self.nowcast).prepare(observed, as_of, batches)
        ms = {k: BASE_MODELS[k] for k in self.models}
        n = len(self.y_)
        bt = rolling_origin(self.y_, ms, self.calib_h, max(n - self.calib_origins, 18))
        if bt.empty:  # too short to back-test: fall back to the plain average
            self.choice_, self.scores_ = "average", pd.Series(dtype=float)
            return self
        avg = bt[bt.model.isin(INCUMBENT_AVERAGE)].groupby(["origin", "h", "target"]).agg(
            actual=("actual", "first"), forecast=("forecast", "mean")).reset_index().assign(model="average")
        bt = pd.concat([bt, avg], ignore_index=True)
        score = bt.assign(ape=(bt.actual - bt.forecast).abs() / bt.actual).groupby("model")["ape"].mean() * 100
        best = score.idxmin()
        self.choice_ = "average" if score["average"] - score[best] <= self.tie_pp else best
        self.scores_ = score.sort_values()
        return self

    def predict(self, h):
        if self.choice_ == "average":
            f = np.mean([safe_forecast(BASE_MODELS[k], self.y_, h) for k in INCUMBENT_AVERAGE], axis=0)
        else:
            f = safe_forecast(BASE_MODELS[self.choice_], self.y_, h)
        idx = pd.period_range(self.y_.index[-1] + 1, periods=h, freq="M")
        return pd.DataFrame({"forecast": f}, index=idx)
