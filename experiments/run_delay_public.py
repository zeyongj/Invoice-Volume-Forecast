"""Real reporting-delay experiment on public data.

The question mirrors the invoice problem: the most recent periods are only partly
reported, so the analyst must estimate their final counts (nowcast).  We use the
public reporting triangle of COVID-19 hospitalisations in Germany (RKI data, curated
by the German COVID-19 Hospitalization Nowcast Hub, Wolffram et al. 2023): for every
reference date it records how many cases were added 0, 1, ..., 80 and >80 days later.

File: data-truth/COVID-19/COVID-19_hospitalizations_preprocessed.csv from
github.com/KITmetricslab/hospitalization-nowcast-hub.  Pass it with --data.

Daily counts are summed into weeks (Mon-Sun).  At each weekly origin T we nowcast the
final counts of the last ``K`` weeks using only what had been reported by T, with:
  raw        what has been reported so far (no correction);
  drop       a forecast from mature weeks only (DACC point combination: damped ETS + Theta
             on log counts), ignoring the partial counts;
  chainladder classical chain-ladder development factors on a weekly lag grid
             (recent-window volume-weighted factors);
  fused      the proposed step: inverse-variance fusion (on the log scale) of the
             chain-ladder nowcast and the model forecast, with each variance taken from
             that method's own past errors at the same lag (only errors already known at T).
All four give 95% intervals from the same empirical-error recipe (raw gets none).
"""
import argparse
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

K = 5              # weeks nowcast at each origin (0 = the week that just ended)
MATURE = 35        # days after week end at which a week counts as mature for the model
CL_WINDOW = 10     # weeks used to estimate each development factor
ERR_WINDOW = 26    # past origins used to estimate error spread
FINAL_LAG = 84     # truth = count reported within 84 days (12 weeks); >99% of the eventual total


def load(path):
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"])
    vcols = [c for c in d.columns if c.startswith("value_") and c != "value_>80d"]
    lags = np.array([int(c[6:-1]) for c in vcols])
    order = np.argsort(lags)
    return d, [vcols[i] for i in order], lags[order]


def triangle(sub, vcols):
    """Daily increments, indexed by reference date, columns = delay in days (0..80)."""
    t = sub.set_index("date")[vcols].astype(float)
    t.columns = range(len(vcols))
    full = pd.date_range(t.index.min(), t.index.max(), freq="D")
    return t.reindex(full).fillna(0.0)


def weekly_known(tri, T):
    """Weekly totals (week ends on Sunday) of what was known on day T."""
    dates = tri.index[tri.index <= T]
    age = (T - dates).days.values               # days since reference date
    vals = tri.loc[dates].values
    mask = np.arange(vals.shape[1])[None, :] <= age[:, None]
    known = (vals * mask).sum(1)
    s = pd.Series(known, index=dates)
    return s.resample("W-SUN").sum()


def final_weekly(tri):
    vals = tri.values[:, :FINAL_LAG + 1]
    return pd.Series(vals.sum(1), index=tri.index).resample("W-SUN").sum()


def model_forecast(y, h):
    """DACC-style point forecast (damped ETS + Theta, log scale) of the next h weeks."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.forecasting.theta import ThetaModel
    z = np.log(np.maximum(y.values, 0) + 1.0)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out.append(ExponentialSmoothing(z, trend="add", damped_trend=True,
                                            initialization_method="estimated").fit().forecast(h))
        except Exception:
            pass
        try:
            out.append(np.asarray(ThetaModel(z, period=1, deseasonalize=False).fit().forecast(h)))
        except Exception:
            pass
    if not out:
        return np.repeat(z[-1], h)
    return np.mean(out, axis=0)          # log scale (log1p)


def run_series(args):
    name, tri, origins = args
    truth = final_weekly(tri)
    hist = {}        # (method, k) -> list of (origin, log error) for error spread
    rows = []
    snaps = {}
    for T in origins:
        snaps[T] = weekly_known(tri, T)
    for T in origins:
        wk = snaps[T]
        ends = wk.index[wk.index <= T]
        targets = ends[-K:]
        # --- chain ladder on a 7-day lag grid, using only information available at T
        grid = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, FINAL_LAG]
        # what each past week looked like at each lag (needs snapshot at end+lag <= T)
        def at_lag(e, L):
            Tl = e + pd.Timedelta(days=L)
            return snaps[Tl].get(e, np.nan) if Tl in snaps else np.nan
        facs = []
        for j in range(len(grid) - 1):
            L0, L1 = grid[j], grid[j + 1]
            cand = [e for e in ends if e + pd.Timedelta(days=L1) <= T][-CL_WINDOW:]
            a = np.array([at_lag(e, L0) for e in cand])
            b = np.array([at_lag(e, L1) for e in cand])
            ok = np.isfinite(a) & np.isfinite(b)
            facs.append(b[ok].sum() / a[ok].sum() if ok.sum() >= 3 and a[ok].sum() > 0 else 1.0)
        # --- model forecast from mature weeks
        mature = wk[wk.index <= T - pd.Timedelta(days=MATURE)]
        mature = mature[mature.index >= mature.index[0] + pd.Timedelta(days=7)]  # drop a partial first week
        hmax = int((targets[-1] - mature.index[-1]).days // 7)
        zf = model_forecast(mature, hmax)
        for k, e in enumerate(targets[::-1]):              # k = 0 is the latest week
            lag = int((T - e).days)
            obs = wk.loc[e]
            j = max(i for i, g in enumerate(grid) if g <= lag)
            cl = obs * np.prod(facs[j:]) if obs > 0 else 0.0
            step = int((e - mature.index[-1]).days // 7)
            est = {"raw": obs, "chainladder": cl}
            est["drop"] = float(np.expm1(zf[step - 1])) if step >= 1 else obs
            zc, zm = np.log1p(cl), np.log1p(max(est["drop"], 0))
            sd = {}
            for m in ("chainladder", "drop"):
                past = [err for (t0, err) in hist.get((m, k), []) if t0 + pd.Timedelta(days=FINAL_LAG + 7 * k) <= T]
                past = past[-ERR_WINDOW:]
                sd[m] = float(np.sqrt(np.mean(np.square(past)))) if len(past) >= 8 else np.nan
            if np.isfinite(sd["chainladder"]) and np.isfinite(sd["drop"]):
                w1, w2 = 1 / max(sd["chainladder"], 1e-3) ** 2, 1 / max(sd["drop"], 1e-3) ** 2
                zfu = (w1 * zc + w2 * zm) / (w1 + w2)
            else:
                zfu = zc
            est["fused"] = float(np.expm1(zfu))
            y = truth.get(e, np.nan)
            if T + pd.Timedelta(days=0) >= truth.index[-1] - pd.Timedelta(days=FINAL_LAG):
                y = np.nan                                     # truth not final yet in the file
            # error-based spreads for the fused method (its own past errors)
            for m, v in est.items():
                if m == "raw":
                    continue
                hist.setdefault((m, k), [])
            if np.isfinite(y):
                for m in ("chainladder", "drop", "fused"):
                    hist[(m, k)].append((T, float(np.log1p(y) - np.log1p(est[m]))))
            past_f = [err for (t0, err) in hist.get(("fused", k), []) if t0 + pd.Timedelta(days=FINAL_LAG + 7 * k) <= T][-ERR_WINDOW:]
            row = {"series": name, "origin": T, "week_end": e, "k": k, "lag": lag, "truth": y}
            for m, v in est.items():
                row[m] = v
            for m, past in (("fused", past_f),
                            ("chainladder", [x for (t0, x) in hist.get(("chainladder", k), []) if t0 + pd.Timedelta(days=FINAL_LAG + 7 * k) <= T][-ERR_WINDOW:]),
                            ("drop", [x for (t0, x) in hist.get(("drop", k), []) if t0 + pd.Timedelta(days=FINAL_LAG + 7 * k) <= T][-ERR_WINDOW:])):
                if len(past) >= 8:
                    lo, hi = np.quantile(past, [0.025, 0.975])
                    z = np.log1p(max(est[m], 0))
                    row[m + "_lo"], row[m + "_hi"] = float(np.expm1(z + lo)), float(np.expm1(z + hi))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "delay_public"))
    ap.add_argument("--start", default="2021-09-05")
    ap.add_argument("--end", default="2024-08-25")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, vcols, lags = load(a.data)
    series = [("DE", "00+")] + [(l, "00+") for l in sorted(d.location.unique()) if l != "DE"] + \
             [("DE", g) for g in sorted(d.age_group.unique()) if g != "00+"]
    origins = pd.date_range(a.start, a.end, freq="W-SUN")
    tasks = []
    for loc, age in series:
        sub = d[(d.location == loc) & (d.age_group == age)]
        tri = triangle(sub, vcols)
        tasks.append((f"{loc}|{age}", tri, origins))
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            res = p.map(run_series, tasks)
    else:
        res = [run_series(t) for t in tasks]
    long = pd.DataFrame([r for rr in res for r in rr])
    long.to_csv(os.path.join(a.out, "delay_long.csv.gz"), index=False, compression="gzip")
    print(summarise(long, a.out).to_string())


def summarise(long, out):
    ev = long.dropna(subset=["truth"])
    ev = ev[ev[["fused_lo", "chainladder_lo", "drop_lo"]].notna().all(1)]
    rows = []
    for k in list(range(K)) + ["all"]:
        g = ev if k == "all" else ev[ev.k == k]
        r = {"k": k, "n": len(g)}
        for m in ("raw", "drop", "chainladder", "fused"):
            r[f"WAPE_{m}"] = 100 * np.abs(g[m] - g.truth).sum() / g.truth.sum()
        for m in ("drop", "chainladder", "fused"):
            r[f"cov95_{m}"] = float(((g.truth >= g[m + "_lo"]) & (g.truth <= g[m + "_hi"])).mean())
        from scipy.stats import wilcoxon
        e1 = np.abs(np.log1p(g.fused) - np.log1p(g.truth))
        e2 = np.abs(np.log1p(g.chainladder) - np.log1p(g.truth))
        r["fused_better_share"] = float((e1 < e2).mean())
        r["wilcoxon_p_fused_vs_cl"] = float(wilcoxon(e1, e2).pvalue)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, "delay_summary.csv"), index=False)
    return s


if __name__ == "__main__":
    main()
