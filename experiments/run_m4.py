"""Out-of-domain check on the M4 monthly series (Makridakis et al., 2020).

Runs the DACC/DACC+ point combinations and their members next to the official M4
benchmarks (Naive2, SES, Holt, Damped, Comb, Theta) on a seeded, category-stratified
random subset of the 48,000 monthly series, horizon 18, and reports sMAPE, MASE and OWA.

Data: Monthly-train.csv, Monthly-test.csv and M4-info.csv from the M4 competition
repository (github.com/Mcompetitions/M4-methods, folder Dataset/). Pass the folder with
--data. No business-day calendar exists for M4, so SimPrior gets a neutral (constant)
business-day input.
"""
import argparse
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from invoicecast import models as M  # noqa: E402

H, S = 18, 12


def smape(y, f):
    return float(np.mean(200 * np.abs(y - f) / (np.abs(y) + np.abs(f))))


def mase(ins, y, f, m=S):
    scale = np.mean(np.abs(ins[m:] - ins[:-m]))
    return float(np.mean(np.abs(y - f)) / scale)


def seasonality_test(x, m=S):
    from statsmodels.tsa.stattools import acf
    if len(x) < 3 * m:
        return False
    r = acf(x, nlags=m, fft=False)
    lim = 1.645 * np.sqrt((1 + 2 * np.sum(r[1:m] ** 2)) / len(x))
    return abs(r[m]) > lim


def seasonal_indices(x, m=S):
    """Classical multiplicative decomposition indices, as in the M4 benchmark code."""
    if not seasonality_test(x, m):
        return np.ones(m)
    from statsmodels.tsa.seasonal import seasonal_decompose
    s = seasonal_decompose(x, model="multiplicative", period=m).seasonal
    return np.asarray(s[:m])


def m4_benchmarks(x):
    """Naive2, SES, Holt, Damped, Comb and Theta as defined by the M4 organisers."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
    si = seasonal_indices(x)
    n = len(x)
    idx_in = np.arange(n) % S
    idx_out = np.arange(n, n + H) % S
    d = x / si[idx_in]
    reseas = si[idx_out]
    out = {"Naive2": np.repeat(d[-1], H) * reseas}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ses = SimpleExpSmoothing(d, initialization_method="estimated").fit().forecast(H)
        holt = ExponentialSmoothing(d, trend="add", initialization_method="estimated").fit().forecast(H)
        damp = ExponentialSmoothing(d, trend="add", damped_trend=True,
                                    initialization_method="estimated").fit().forecast(H)
    out["SES"] = ses * reseas
    out["Holt"] = holt * reseas
    out["Damped"] = damp * reseas
    out["Comb"] = (out["SES"] + out["Holt"] + out["Damped"]) / 3
    # Theta (Assimakopoulos & Nikolopoulos 2000) as in the M4 benchmark code: SES on the
    # deseasonalised data plus half the slope of the linear trend line.
    t = np.arange(1, n + 1)
    b, a = np.polyfit(t, d, 1)
    # standard form: forecast = SES forecast + b/2 * (h - 1 + 1/alpha - (1-alpha)^n/alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SimpleExpSmoothing(d, initialization_method="estimated").fit()
    al = max(float(fit.params["smoothing_level"]), 1e-3)
    hh = np.arange(1, H + 1)
    drift = 0.5 * b * (hh - 1 + 1 / al - ((1 - al) ** n) / al)
    out["Theta"] = (fit.forecast(H) + drift) * reseas
    return {k: np.maximum(np.asarray(v, float), 0.0) for k, v in out.items()}


def run_one(args):
    sid, x, y, start_month = args
    idx = pd.period_range(pd.Period(f"2000-{start_month:02d}", "M"), periods=len(x), freq="M")
    ys = pd.Series(x, index=idx)
    bd = pd.Series(21.0, index=pd.period_range(idx[0], periods=len(x) + H, freq="M"))
    fc = m4_benchmarks(x)
    fc["sNaive"] = M.seasonal_naive(ys, H)
    for name in ("ets_damped", "theta", "loglinear", "simprior"):
        fc[name] = M.safe_forecast(M.BASE_MODELS[name], ys, H, bd if name == "simprior" else None)
    fc["DACC"] = (fc["ets_damped"] + fc["theta"] + fc["loglinear"]) / 3
    fc["DACC+"] = (fc["ets_damped"] + fc["theta"] + fc["loglinear"] + fc["simprior"]) / 4
    rows = []
    for k, f in fc.items():
        rows.append({"id": sid, "method": k, "smape": smape(y, f), "mase": mase(x, y, f)})
    return rows


def load(data, n, seed):
    tr = pd.read_csv(os.path.join(data, "Monthly-train.csv"), index_col=0)
    te = pd.read_csv(os.path.join(data, "Monthly-test.csv"), index_col=0)
    info = pd.read_csv(os.path.join(data, "M4-info.csv"), index_col=0)
    info = info.loc[tr.index]
    rng = np.random.default_rng(seed)
    if n <= 0 or n >= len(info):
        n = len(info)
    pick = []
    for cat, g in info.groupby("category"):
        k = len(g) if n == len(info) else int(round(n * len(g) / len(info)))
        pick += list(rng.choice(g.index.values, size=k, replace=False))
    tasks = []
    for sid in sorted(pick):
        x = tr.loc[sid].dropna().values.astype(float)
        y = te.loc[sid].dropna().values.astype(float)
        sd = str(info.loc[sid, "StartingDate"])
        try:
            mo = pd.to_datetime(sd, dayfirst=True).month
        except Exception:
            mo = 1
        tasks.append((sid, x, y, mo))
    return tasks, info.loc[sorted(pick), "category"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = all 48,000 series")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "m4"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from invoicecast.simprior import get_simprior
    get_simprior()  # train / load once before forking
    tasks, cats = load(a.data, a.n, a.seed)
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        res = p.map(run_one, tasks, chunksize=8)
    long = pd.DataFrame([r for rr in res for r in rr])
    long["category"] = long["id"].map(cats)
    long.to_csv(os.path.join(a.out, "m4_long.csv"), index=False)
    summ = long.groupby("method")[["smape", "mase"]].mean()
    n2 = summ.loc["Naive2"]
    summ["owa"] = 0.5 * (summ["smape"] / n2["smape"] + summ["mase"] / n2["mase"])
    summ = summ.sort_values("owa")
    summ.to_csv(os.path.join(a.out, "m4_summary.csv"))
    print(f"{len(tasks)} series")
    print(summ.round(4))


if __name__ == "__main__":
    main()
