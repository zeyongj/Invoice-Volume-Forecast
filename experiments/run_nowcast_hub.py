"""Usage: git clone https://github.com/KITmetricslab/hospitalization-nowcast-hub, then
    python experiments/run_nowcast_hub.py path/to/hospitalization-nowcast-hub

Compare DACC's chain-ladder nowcast and fusion with the archived nowcasts of the
German COVID-19 Hospitalization Nowcast Hub (Wolffram et al. 2023), same targets.

Targets: 7-day hospitalisation sums ending on the Sundays 1, 8, 15 and 22 days before each
Monday forecast date in 2021-11-22..2022-04-25, for DE, the 16 states and 6 age groups.
Truth: counts reported within 80 days. Our methods use only increments reported by the
forecast date (from the current preprocessed triangle, so without real-time data glitches).
"""
import os, sys, warnings, glob
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_delay_public as R

HUB = sys.argv[1] if len(sys.argv) > 1 else "hospitalization-nowcast-hub"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "nowcast_hub")
FINAL = 80
ERRW, CLW, MATURE = 26, 10, 35

def run(args):
    name, tri = args
    truth = pd.Series(tri.values[:, :FINAL + 1].sum(1), index=tri.index).resample("W-SUN").sum()
    origins = pd.date_range("2021-05-31", "2022-04-25", freq="W-MON")
    snaps = {T: R.weekly_known(tri, T) for T in origins}
    hist, rows = {}, []
    for T in origins:
        wk = snaps[T]
        ends = wk.index[wk.index < T]
        targets = ends[-4:]
        grid = [1 + 7 * i for i in range(12)] + [FINAL]
        def at_lag(e, L):
            Tl = e + pd.Timedelta(days=L)
            return snaps[Tl].get(e, np.nan) if Tl in snaps else np.nan
        facs = []
        for j in range(len(grid) - 1):
            L0, L1 = grid[j], grid[j + 1]
            cand = [e for e in ends if e + pd.Timedelta(days=L1) <= T][-CLW:]
            if L1 == FINAL:   # final lag: use truth-at-80 only when known by T
                a = np.array([at_lag(e, L0) for e in cand]); b = np.array([truth.get(e, np.nan) for e in cand])
            else:
                a = np.array([at_lag(e, L0) for e in cand]); b = np.array([at_lag(e, L1) for e in cand])
            ok = np.isfinite(a) & np.isfinite(b)
            facs.append(b[ok].sum() / a[ok].sum() if ok.sum() >= 3 and a[ok].sum() > 0 else 1.0)
        mature = wk[wk.index <= T - pd.Timedelta(days=MATURE)]
        mature = mature[mature.index >= mature.index[0] + pd.Timedelta(days=7)]
        hmax = int((targets[-1] - mature.index[-1]).days // 7)
        zf = R.model_forecast(mature, hmax)
        for k, e in enumerate(targets[::-1]):
            lag = int((T - e).days); obs = wk.loc[e]
            j = max(i for i, g in enumerate(grid) if g <= lag)
            cl = obs * np.prod(facs[j:]) if obs > 0 else 0.0
            step = int((e - mature.index[-1]).days // 7)
            drop = float(np.expm1(zf[step - 1])) if step >= 1 else obs
            zc, zm = np.log1p(cl), np.log1p(max(drop, 0))
            def past(m):
                return [x for (t0, x) in hist.get((m, k), []) if t0 + pd.Timedelta(days=FINAL + 7 * k + 1) <= T][-ERRW:]
            sd = {m: (np.sqrt(np.mean(np.square(past(m)))) if len(past(m)) >= 8 else np.nan) for m in ("cl", "drop")}
            if np.isfinite(sd["cl"]) and np.isfinite(sd["drop"]):
                w1, w2 = 1 / max(sd["cl"], 1e-3) ** 2, 1 / max(sd["drop"], 1e-3) ** 2
                zfu = (w1 * zc + w2 * zm) / (w1 + w2)
            else:
                zfu = zc
            est = {"raw": obs, "cl": cl, "drop": drop, "fused": float(np.expm1(zfu))}
            y = truth.get(e, np.nan)
            for m in ("cl", "drop", "fused"):
                hist.setdefault((m, k), []).append((T, float(np.log1p(y) - np.log1p(est[m]))))
            row = {"series": name, "forecast_date": T, "target_end_date": e, "k": k, "truth": y, **est}
            for m in ("cl", "fused"):
                p = past(m)
                if len(p) >= 8:
                    lo, hi = np.quantile(p, [0.025, 0.975]); z = np.log1p(max(est[m], 0))
                    row[m + "_lo"], row[m + "_hi"] = float(np.expm1(z + lo)), float(np.expm1(z + hi))
            rows.append(row)
    return rows

def evaluate(ours, hub, out):
    from scipy.stats import wilcoxon
    key=["series","forecast_date","target_end_date"]
    W=ours.set_index(key)
    M=hub.pivot_table(index=key,columns="model",values="med")
    L=hub.pivot_table(index=key,columns="model",values="lo"); H=hub.pivot_table(index=key,columns="model",values="hi")
    df=W.join(M,how="left")
    models=[c for c in M.columns]
    ape=lambda f: (df[f]-df.truth).abs()/df.truth
    print("rows",len(df),"truth>0", (df.truth>0).mean())
    df=df[df.truth>0]
    rows=[]
    for m in ["fused","cl","raw","drop"]+models:
        sel=df[m].notna()
        r={"method":m,"n":int(sel.sum()),"MAPE":ape(m)[sel].mean()*100,"WAPE":(df[m]-df.truth).abs()[sel].sum()/df.truth[sel].sum()*100}
        if m in models:
            cov=((df.truth>=L.reindex(df.index)[m])&(df.truth<=H.reindex(df.index)[m]))[sel].mean()
            e1=ape("fused")[sel]; e2=ape(m)[sel]; d=(e1-e2)
            od=d.groupby(level="forecast_date").mean()
            r.update({"cov95":cov*100,"fused_better_share":(e1<e2).mean()*100,"p_forecasts":wilcoxon(d).pvalue,"p_dates":wilcoxon(od).pvalue,"dates_fused_better":f"{(od<0).sum()}/{len(od)}",
                      "MAPE_fused_same_rows":e1.mean()*100})
        elif m in ("fused","cl"):
            r["cov95"]=((df.truth>=df[m+"_lo"])&(df.truth<=df[m+"_hi"])).mean()*100
        rows.append(r)
    T=pd.DataFrame(rows).sort_values("MAPE")
    pd.set_option("display.width",250)
    print(T.to_string(index=False,float_format=lambda x:f"{x:.4g}"))
    # by k for DE|00+ and all
    print("\nMAPE by weeks back (k) on rows where all 8 full models present:")
    full=[m for m in models if m not in ("ILM-prop","RKI-weekly_report")]
    c=df[df[full].notna().all(1)]
    tab={m:((c[m]-c.truth).abs()/c.truth).groupby(c.k).mean()*100 for m in ["fused","cl"]+full}
    print(pd.DataFrame(tab).T.round(1).sort_values(0).to_string())
    print("common rows", len(c))
    T.to_csv(os.path.join(out, "hub_compare_summary.csv"), index=False)
    print("\nChain-ladder against each model (Wilcoxon over forecast dates):")
    for m in models:
        sel = df[m].notna()
        if not sel.any():
            continue
        dd = (ape("cl")[sel] - ape(m)[sel]).groupby(level="forecast_date").mean()
        print(f"  {m:27s} n={sel.sum():4d} CL {ape('cl')[sel].mean()*100:.2f} vs {ape(m)[sel].mean()*100:.2f} "
              f"CL better on {(dd < 0).sum()}/{len(dd)} dates, p={wilcoxon(dd).pvalue:.3g}")


if __name__ == "__main__":
    d, vcols, lags = R.load(f"{HUB}/data-truth/COVID-19/COVID-19_hospitalizations_preprocessed.csv")
    series = [("DE", "00+")] + [(l, "00+") for l in sorted(d.location.unique()) if l != "DE"] + \
             [("DE", g) for g in sorted(d.age_group.unique()) if g != "00+"]
    tasks = [(f"{l}|{g}", R.triangle(d[(d.location == l) & (d.age_group == g)], vcols)) for l, g in series]
    from multiprocessing import Pool
    with Pool(4) as p:
        res = p.map(run, tasks)
    ours = pd.DataFrame([r for rr in res for r in rr])
    ours = ours[(ours.forecast_date >= "2021-11-22")]
    # hub submissions: median and 95% quantiles for the same targets
    hub = []
    for f in glob.glob(f"{HUB}/data-processed/*/*.csv"):
        m = os.path.basename(os.path.dirname(f))
        x = pd.read_csv(f)
        x = x[(x["type"] == "quantile") & x["quantile"].isin([0.025, 0.5, 0.975])]
        x["series"] = x.location + "|" + x.age_group
        x = x.pivot_table(index=["series", "forecast_date", "target_end_date"], columns="quantile", values="value").reindex(columns=[0.025, 0.5, 0.975])
        x.columns = ["lo", "med", "hi"]
        x = x.reset_index()
        x["model"] = m
        hub.append(x)
    hub = pd.concat(hub)
    hub["forecast_date"] = pd.to_datetime(hub.forecast_date); hub["target_end_date"] = pd.to_datetime(hub.target_end_date)
    os.makedirs(OUT, exist_ok=True)
    evaluate(ours, hub, OUT)
