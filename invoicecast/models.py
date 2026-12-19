"""Point forecasters for short monthly count series.

Every forecaster has the signature ``f(y, h, bd=None) -> np.ndarray`` where
``y`` is a positive series indexed by monthly ``pd.Period``, ``h`` the horizon
and ``bd`` an optional business-day series covering history and horizon.
Models work on the log scale (multiplicative structure) and return medians.

With 24-40 observations, only parsimonious models are identifiable; the set
below is deliberately small and robust rather than exhaustive.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEASON = 12


def _future(y: pd.Series, h: int) -> pd.PeriodIndex:
    return pd.period_range(y.index[-1] + 1, periods=h, freq="M")


# --------------------------------------------------------------------------- baselines


def naive(y, h, bd=None):
    return np.repeat(y.iloc[-1], h)


def seasonal_naive(y, h, bd=None):
    v = y.values
    return np.array([v[len(v) - SEASON + (i % SEASON)] for i in range(h)])


def seasonal_growth(y, h, bd=None):
    """Seasonal naive scaled by the trailing 12-month growth (an analyst's rule of thumb)."""
    v = y.values
    if len(v) < 2 * SEASON:
        return seasonal_naive(y, h)
    g = v[-SEASON:].sum() / v[-2 * SEASON:-SEASON].sum()
    return np.array([v[len(v) - SEASON + (i % SEASON)] * g ** (1 + i // SEASON) for i in range(h)])


# --------------------------------------------------------------------------- statistical models


def ets_damped(y, h, bd=None):
    """Additive damped-trend ETS with additive seasonality on log counts."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    z = np.log(y.values)
    seasonal = "add" if len(z) >= 2 * SEASON + 2 else None
    m = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal=seasonal,
                             seasonal_periods=SEASON if seasonal else None,
                             initialization_method="estimated").fit(optimized=True)
    return np.exp(m.forecast(h))


def theta(y, h, bd=None):
    """Theta method (SES with drift) on seasonally adjusted counts."""
    from statsmodels.tsa.forecasting.theta import ThetaModel

    s = pd.Series(y.values, index=y.index.to_timestamp())
    deseas = len(s) >= 2 * SEASON
    m = ThetaModel(s, period=SEASON, deseasonalize=deseas, method="additive" if not deseas else "auto").fit()
    return np.asarray(m.forecast(h))


def sarima(y, h, bd=None):
    """Airline model SARIMA(0,1,1)(0,1,1)_12 on log counts (falls back to ARIMA(0,1,1)+drift)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    z = np.log(y.values)
    if len(z) >= 2 * SEASON + 2:
        m = SARIMAX(z, order=(0, 1, 1), seasonal_order=(0, 1, 1, SEASON))
    else:
        m = SARIMAX(z, order=(0, 1, 1), trend="t")
    r = m.fit(disp=False, maxiter=200)
    return np.exp(r.forecast(h))


def _design(idx: pd.PeriodIndex, t0: int, bd: pd.Series | None, k: int = 2) -> np.ndarray:
    t = np.arange(t0, t0 + len(idx), dtype=float)
    mon = idx.month.values
    cols = [np.ones(len(idx)), t]
    for j in range(1, k + 1):
        cols += [np.sin(2 * np.pi * j * mon / 12), np.cos(2 * np.pi * j * mon / 12)]
    if bd is not None:
        cols.append(np.log(bd.reindex(idx).values))
    return np.column_stack(cols)


def loglinear(y, h, bd=None, k=2, ridge=1e-3, damp=0.97):
    """log y = a + b t + Fourier(k) [+ c log business days], with a damped trend.

    The fitted slope is damped geometrically over the horizon (phi=``damp``),
    which guards against extrapolating a growth spurt from a short sample.
    """
    X = _design(y.index, 0, bd, k)
    z = np.log(y.values)
    # recency weights: half-life of 18 months
    w = 0.5 ** ((len(z) - 1 - np.arange(len(z))) / 18.0)
    W = np.sqrt(w)[:, None]
    A = X * W
    beta = np.linalg.solve(A.T @ A + ridge * np.eye(X.shape[1]), A.T @ (z * W[:, 0]))
    fut = _future(y, h)
    Xf = _design(fut, len(z), bd, k)
    # damped trend: replace t by t_last + sum_{i<=j} damp^i
    steps = np.cumsum(damp ** np.arange(1, h + 1))
    Xf[:, 1] = (len(z) - 1) + steps
    return np.exp(Xf @ beta)


def gbm(y, h, bd=None):
    """Gradient boosting on year-over-year growth (direct strategy, tiny trees).

    Included as the machine-learning baseline; with ~30 points it is mainly
    a check that flexible learners do not help in this regime.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    v = np.log(y.values)
    if len(v) < SEASON + 6:
        return seasonal_naive(y, h)
    yoy = v[SEASON:] - v[:-SEASON]
    out = []
    for step in range(1, h + 1):
        X, T = [], []
        for i in range(3, len(yoy) - step + 1):
            X.append([yoy[i - 1], yoy[i - 3:i].mean(), (i + step) % 12])
            T.append(yoy[i - 1 + step])
        if len(X) < 5:
            g = yoy[-3:].mean()
        else:
            mdl = GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.1,
                                            subsample=1.0, random_state=0).fit(X, T)
            g = mdl.predict([[yoy[-1], yoy[-3:].mean(), (len(yoy) + step) % 12]])[0]
        out.append(np.exp(v[len(v) - SEASON + ((step - 1) % SEASON)] + g * (1 + (step - 1) // SEASON)))
    return np.array(out)


# --------------------------------------------------------------------------- wrappers


def per_business_day(model):
    """Forecast volume per business day, then multiply back (elasticity 1)."""

    def f(y, h, bd=None):
        if bd is None:
            return model(y, h)
        r = y / bd.reindex(y.index).values
        fut = _future(y, h)
        return model(r, h) * bd.reindex(fut).values

    f.__name__ = model.__name__ + "_bd"
    return f


def simprior(y, h, bd=None):
    """Global ridge model pre-trained on synthetic series (see ``simprior.py``)."""
    from .simprior import simprior as _sp

    return _sp(y, h, bd)


BASE_MODELS = {
    "snaive": seasonal_naive,
    "seasonal_growth": seasonal_growth,
    "ets_damped": ets_damped,
    "theta": theta,
    "sarima": sarima,
    "loglinear": loglinear,
    "gbm": gbm,
    "simprior": simprior,
}

# members of the proposed combination (DACC+): diverse, damped or mean-reverting models plus the
# synthetic-prior global model.  ("ets_damped", "theta", "loglinear") is the original DACC.
COMBO_MEMBERS = ("ets_damped", "theta", "loglinear", "simprior")


def safe_forecast(model, y, h, bd=None) -> np.ndarray:
    """Run a model; fall back to seasonal naive if it fails or returns nonsense."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = np.asarray(model(y, h, bd), dtype=float)
        if f.shape != (h,) or not np.all(np.isfinite(f)) or np.any(f <= 0):
            raise ValueError("bad forecast")
        # guard against explosive extrapolation from tiny samples
        cap = 3.0 * np.max(y.values)
        return np.clip(f, 0.2 * np.min(y.values), cap)
    except Exception:
        return seasonal_naive(y, h) if len(y) >= SEASON else naive(y, h)
