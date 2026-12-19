"""Rolling-origin evaluation, scale-free error metrics and forecast-comparison tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import SEASON, safe_forecast


# --------------------------------------------------------------------------- metrics


def mase_scale(y_train: np.ndarray, m: int = SEASON) -> float:
    """In-sample MAE of the seasonal naive forecast (falls back to lag-1)."""
    y = np.asarray(y_train, float)
    d = np.abs(y[m:] - y[:-m]) if len(y) > m + 2 else np.abs(np.diff(y))
    s = d.mean()
    return s if s > 0 else 1.0


def smape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return 200.0 * np.mean(np.abs(a - f) / (np.abs(a) + np.abs(f)))


def mape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return 100.0 * np.mean(np.abs(a - f) / np.abs(a))


def bias_pct(a, f):
    """Mean percentage error, positive = forecasts too high."""
    a, f = np.asarray(a, float), np.asarray(f, float)
    return 100.0 * np.mean((f - a) / a)


def interval_score(a, lo, hi, alpha):
    """Winkler / interval score (lower is better)."""
    a, lo, hi = map(lambda x: np.asarray(x, float), (a, lo, hi))
    return np.mean((hi - lo) + 2 / alpha * (lo - a) * (a < lo) + 2 / alpha * (a - hi) * (a > hi))


# --------------------------------------------------------------------------- rolling origin


def rolling_origin(y: pd.Series, models: dict, h: int, first_origin: int, bd: pd.Series | None = None,
                   step: int = 1, truth: pd.Series | None = None) -> pd.DataFrame:
    """Expanding-window evaluation.

    For every origin o (number of training months, from ``first_origin`` to
    ``len(y)-1``) each model forecasts up to ``h`` steps; rows are kept only
    where the actual is known.  ``truth`` (default ``y``) supplies actuals.
    Returns long format: origin, model, h, target, actual, forecast, scale.
    """
    truth = y if truth is None else truth
    rows = []
    for o in range(first_origin, len(y), step):
        tr = y.iloc[:o]
        hh = min(h, len(truth) - o)
        if hh <= 0:
            break
        sc = mase_scale(tr.values)
        for name, mdl in models.items():
            f = safe_forecast(mdl, tr, hh, bd)
            for k in range(hh):
                rows.append((o, name, k + 1, truth.index[o + k], truth.iloc[o + k], f[k], sc))
    return pd.DataFrame(rows, columns=["origin", "model", "h", "target", "actual", "forecast", "scale"])


def summarise(bt: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    g = bt.assign(ae=lambda d: (d.actual - d.forecast).abs(),
                  ape=lambda d: (d.actual - d.forecast).abs() / d.actual,
                  spe=lambda d: 2 * (d.actual - d.forecast).abs() / (d.actual.abs() + d.forecast.abs()),
                  pe=lambda d: (d.forecast - d.actual) / d.actual,
                  se=lambda d: (d.actual - d.forecast) ** 2)
    out = g.groupby(list(by)).agg(MASE=("ae", "mean"), scale=("scale", "mean"), MAPE=("ape", "mean"),
                                  sMAPE=("spe", "mean"), bias=("pe", "mean"), RMSE=("se", "mean"),
                                  n=("ae", "size"))
    # MASE as mean of scaled errors
    out["MASE"] = g.assign(se_=g.ae / g.scale).groupby(list(by))["se_"].mean()
    out["MAPE"] *= 100
    out["sMAPE"] *= 100
    out["bias"] *= 100
    out["RMSE"] = np.sqrt(out["RMSE"])
    return out.drop(columns="scale")


# --------------------------------------------------------------------------- tests


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    ``e1``/``e2`` are forecast errors of two methods on the same targets.
    Returns (statistic, two-sided p-value); negative statistic = method 1 better.
    """
    d = np.abs(np.asarray(e1)) ** power - np.abs(np.asarray(e2)) ** power
    n = len(d)
    if n < 4 or np.allclose(d, d[0]):
        return np.nan, np.nan
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        var = gam[0] / n
    dm = dbar / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def dm_by_horizon(bt: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """DM test of model ``a`` vs ``b`` at each horizon (absolute-error loss)."""
    rows = []
    for h, g in bt.groupby("h"):
        p = g.pivot_table(index="target", columns="model", values="forecast")
        act = g.groupby("target")["actual"].first().reindex(p.index)
        if a not in p or b not in p:
            continue
        s, pv = diebold_mariano(act - p[a], act - p[b], h=int(h))
        rows.append((h, len(p), s, pv))
    return pd.DataFrame(rows, columns=["h", "n", "dm_stat", "p_value"])
