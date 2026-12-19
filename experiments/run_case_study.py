"""Case study on one monthly count series with an upload (reporting) triangle.

By default it runs on the synthetic surrogate in ``data/``; point it at your
own CSV files to reproduce the analysis on private data (nothing is uploaded).

    python experiments/run_case_study.py                         # synthetic
    python experiments/run_case_study.py --counts my_counts.csv \\
        --batches my_batches.csv --as-of 2026-11-24 --out my_results

Parts
  A  rolling-origin back-test on mature months (all models, combinations,
     the select-best incumbent; Diebold-Mariano tests; interval coverage)
  B  pseudo-real-time experiment: incomplete recent months are re-created
     with the series' own estimated delay curve, and each treatment of them
     (drop / raw / nowcast / fused / oracle) is scored against final values
  C  the production forecast as of the data date
"""
from __future__ import annotations

import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from invoicecast.data import (DelayModel, business_days, load_monthly_counts,  # noqa: E402
                              load_upload_batches, simulate_reporting)
from invoicecast.evaluation import dm_by_horizon, interval_score, mase_scale, rolling_origin, summarise  # noqa: E402
from invoicecast.forecaster import DelayAwareForecaster, SelectBestForecaster, mature_only  # noqa: E402
from invoicecast.models import BASE_MODELS, safe_forecast  # noqa: E402
from invoicecast.nowcast import ChainLadderNowcaster, ParametricNowcaster  # noqa: E402

COMB3 = ("ets_damped", "theta", "loglinear")
COMB4 = ("ets_damped", "theta", "sarima", "loglinear")
COMB_SP = ("ets_damped", "theta", "loglinear", "simprior")   # DACC+: COMB3 plus SimPrior


def part_a(y: pd.Series, bd: pd.Series, h: int, first: int) -> dict:
    """Rolling origin on mature months, including nested select-best and conformal intervals."""
    ms = dict(BASE_MODELS)
    bt = rolling_origin(y, ms, h, first, bd)
    extra = []
    for o in range(first, len(y)):
        tr = y.iloc[:o]
        hh = min(h, len(y) - o)
        sc = mase_scale(tr.values)
        as_of = tr.index[-1].end_time.normalize() + pd.Timedelta(days=365)  # all mature
        sb = SelectBestForecaster().fit(tr, as_of)
        f_sb = sb.predict(hh)["forecast"].values
        for name, members, bc in (("COMB3", COMB3, False), ("COMB4", COMB4, False), ("COMB3-bc", COMB3, True),
                                  ("COMB-SP", COMB_SP, False)):
            m = DelayAwareForecaster(members=members, nowcast="drop", bias_correct=bc).fit(tr, as_of, None, bd)
            fc = m.predict(hh)
            for k in range(hh):
                extra.append((o, name, k + 1, y.index[o + k], y.iloc[o + k], fc["forecast"].iloc[k], sc,
                              fc["lo80"].iloc[k], fc["hi80"].iloc[k], fc["lo95"].iloc[k], fc["hi95"].iloc[k]))
        for k in range(hh):
            extra.append((o, "SelectBest", k + 1, y.index[o + k], y.iloc[o + k], f_sb[k], sc,
                          np.nan, np.nan, np.nan, np.nan))
    ex = pd.DataFrame(extra, columns=["origin", "model", "h", "target", "actual", "forecast", "scale",
                                      "lo80", "hi80", "lo95", "hi95"])
    allbt = pd.concat([bt, ex], ignore_index=True)
    summ = summarise(allbt).sort_values("MASE")
    iv = ex.dropna(subset=["lo95"])
    cov = iv.groupby("model").apply(lambda d: pd.Series({
        "cov80": ((d.actual >= d.lo80) & (d.actual <= d.hi80)).mean(),
        "cov95": ((d.actual >= d.lo95) & (d.actual <= d.hi95)).mean(),
        "is95_scaled": interval_score(d.actual, d.lo95, d.hi95, 0.05) / d.scale.mean()}))
    dms = []
    for a, b in (("COMB3", "SelectBest"), ("COMB3", "theta"), ("COMB3", "ets_damped"), ("COMB3", "snaive"),
                 ("COMB3", "COMB4"), ("COMB-SP", "SelectBest"), ("COMB-SP", "COMB3"), ("COMB-SP", "theta")):
        d = dm_by_horizon(allbt, a, b)
        d.insert(0, "comparison", f"{a} vs {b}")
        dms.append(d)
    by_h = allbt.assign(ape=(allbt.actual - allbt.forecast).abs() / allbt.actual * 100) \
        .pivot_table(index="model", columns="h", values="ape")
    return {"backtest": allbt, "summary": summ, "coverage": cov, "dm": pd.concat(dms), "ape_by_h": by_h}


def _b_task(args):
    y, bd, delay, o, r, h, as_of_lag = args
    rng = np.random.default_rng(1000 * o + r)
    train_final = y.iloc[:o]
    truth = y.iloc[o:o + h]
    as_of = train_final.index[-1].end_time.normalize() + pd.Timedelta(days=as_of_lag)
    scale = mase_scale(train_final.values)
    rep = simulate_reporting(train_final, as_of, delay, rng, detailed_last=6)
    obs, b = rep["observed"], rep["batches"]
    oracle = lambda ob, a: train_final.reindex(ob.index)  # noqa: E731
    variants = {"drop": "drop", "raw": "raw", "nowcast": "chainladder", "fused": "fused", "oracle": oracle}
    rows = []
    for tag, members, vks in (("COMB3", COMB3, list(variants)), ("COMB-SP", COMB_SP, ["drop", "fused", "oracle"])):
        for vk in vks:
            m = DelayAwareForecaster(members=members, nowcast=variants[vk], calib_origins=6,
                                     nowcaster=ChainLadderNowcaster(n_boot=200, seed=r))
            m.fit(obs, as_of, b, bd)
            hh = int((truth.index[-1] - m.y_.index[-1]).n)
            f = m.predict(hh)["forecast"].reindex(truth.index)
            rows += [(o, r, f"{tag} ({vk})", k + 1, t, a, f[t], scale) for k, (t, a) in enumerate(truth.items())]
    sb = SelectBestForecaster(calib_origins=6).fit(obs, as_of)
    hh = int((truth.index[-1] - sb.y_.index[-1]).n)
    f = sb.predict(hh)["forecast"].reindex(truth.index)
    rows += [(o, r, "SelectBest (drop)", k + 1, t, a, f[t], scale) for k, (t, a) in enumerate(truth.items())]
    return rows


def part_b(y: pd.Series, bd: pd.Series, delay: DelayModel, origins: list, h: int, reps: int, as_of_lag: int,
           jobs: int = 1) -> pd.DataFrame:
    """Pseudo-real-time: recreate incomplete months at each origin and score each treatment."""
    from multiprocessing import Pool

    tasks = [(y, bd, delay, o, r, h, as_of_lag) for o in origins if o < len(y) for r in range(reps)]
    if jobs > 1:
        with Pool(jobs) as pool:
            res = pool.map(_b_task, tasks)
    else:
        res = [_b_task(t) for t in tasks]
    return pd.DataFrame([r for rr in res for r in rr],
                        columns=["origin", "rep", "model", "h", "target", "actual", "forecast", "scale"])


def part_c(obs: pd.Series, batches: pd.DataFrame, as_of: pd.Timestamp, bd: pd.Series, until: str,
           members: tuple = COMB3) -> dict:
    m = DelayAwareForecaster(members=members, nowcast="fused").fit(obs, as_of, batches, bd)
    h = int((pd.Period(until, "M") - m.y_.index[-1]).n)
    fc = m.predict(h)
    m.bias_correct = True
    fc_bc = m.predict(h)
    m.bias_correct = False
    sb = SelectBestForecaster().fit(obs, as_of)
    hs = int((pd.Period(until, "M") - sb.y_.index[-1]).n)
    fsb = sb.predict(hs)
    return {"model": m, "forecast": fc, "forecast_bc": fc_bc, "nowcast": m.nowcast_table_, "selectbest": fsb, "sb_choice": sb.choice_}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=os.path.join(HERE, "..", "data", "synthetic_monthly_counts.csv"))
    ap.add_argument("--batches", default=os.path.join(HERE, "..", "data", "synthetic_upload_batches.csv"))
    ap.add_argument("--as-of", default=None, help="date the counts were pulled (default: read data/meta.json)")
    ap.add_argument("--country", default="CA")
    ap.add_argument("--subdiv", default=None)
    ap.add_argument("--h", type=int, default=6)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--until", default=None, help="last month to forecast (default: December of next year)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "case_study"))
    ap.add_argument("--members", default="COMB3", choices=["COMB3", "COMB-SP"],
                    help="combination used for the production forecast (part C)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    obs = load_monthly_counts(args.counts)
    batches = load_upload_batches(args.batches)
    if args.as_of:
        as_of = pd.Timestamp(args.as_of)
    else:
        with open(os.path.join(os.path.dirname(args.counts), "meta.json")) as fh:
            as_of = pd.Timestamp(json.load(fh)["as_of"])
    bd = business_days(pd.period_range(obs.index.min() - 24, obs.index.max() + 30, freq="M"),
                       args.country, args.subdiv)
    y = mature_only(obs, as_of)
    print(f"{len(obs)} months, {len(y)} mature as of {as_of.date()}")

    # ---- A
    first = max(len(y) - 12, 18)
    A = part_a(y, bd, args.h, first)
    A["summary"].to_csv(os.path.join(args.out, "A_summary.csv"))
    A["coverage"].to_csv(os.path.join(args.out, "A_coverage.csv"))
    A["dm"].to_csv(os.path.join(args.out, "A_dm_tests.csv"), index=False)
    A["ape_by_h"].to_csv(os.path.join(args.out, "A_ape_by_horizon.csv"))
    A["backtest"].to_csv(os.path.join(args.out, "A_backtest_long.csv"), index=False)
    print(A["summary"].round(3), A["coverage"].round(3), A["dm"].round(3), sep="\n\n")

    # ---- delay curve of this series
    pn = ParametricNowcaster().fit(obs, batches, as_of)
    delay = DelayModel(mu=pn.mu, scale=pn.scale, mu_sd=6.0, scale_sd=0.25)
    nc = ChainLadderNowcaster(n_boot=500).fit_predict(obs, batches, as_of)
    nc.table.to_csv(os.path.join(args.out, "nowcast_table.csv"))
    from invoicecast.nowcast import cumulative_paths
    cumulative_paths(obs, batches, as_of).to_csv(os.path.join(args.out, "cumulative_paths.csv"), index=False)

    # ---- B
    origins = list(range(max(len(y) - 12, 24), len(y)))
    lag_now = int((as_of - obs.index[-1].end_time.normalize()).days)  # e.g. -6: last month in progress
    B = part_b(y, bd, delay, origins, args.h, args.reps, as_of_lag=lag_now, jobs=args.jobs)
    B.to_csv(os.path.join(args.out, "B_realtime_long.csv"), index=False)
    for a, b in (("COMB-SP (fused)", "SelectBest (drop)"), ("COMB-SP (fused)", "COMB3 (fused)")):
        Bm = B.groupby(["origin", "rep", "model", "h"], as_index=False)[["actual", "forecast"]].first()
        d = Bm.pivot_table(index=["origin", "rep", "h"], columns="model", values=["forecast", "actual"])
        e1 = (d[("actual", a)] - d[("forecast", a)]).abs() / d[("actual", a)]
        e2 = (d[("actual", b)] - d[("forecast", b)]).abs() / d[("actual", b)]
        print(f"B: {a} vs {b}: MAPE {100*e1.mean():.2f} vs {100*e2.mean():.2f}, wins {(e1 < e2).mean():.2f}")
    Bs = summarise(B).sort_values("MASE")
    Bs.to_csv(os.path.join(args.out, "B_summary.csv"))
    print(Bs.round(3))

    # ---- C
    until = args.until or f"{obs.index[-1].year + 1}-12"
    C = part_c(obs, batches, as_of, bd, until, COMB3 if args.members == "COMB3" else COMB_SP)
    C["forecast"].to_csv(os.path.join(args.out, "C_forecast.csv"))
    C["forecast_bc"].to_csv(os.path.join(args.out, "C_forecast_bias_corrected.csv"))
    if C["nowcast"] is not None:
        C["nowcast"].to_csv(os.path.join(args.out, "C_nowcast_fused.csv"))
    C["selectbest"].to_csv(os.path.join(args.out, "C_selectbest_forecast.csv"))
    fc = C["forecast"]
    yr = obs.index[-1].year + 1
    sel = fc[fc.index.year == yr]
    meta = {"as_of": str(as_of.date()), "delay_mu": pn.mu, "delay_scale": pn.scale,
            "selectbest_choice": C["sb_choice"],
            "next_year_total": float(sel["forecast"].sum()),
            # conservative: monthly errors assumed perfectly correlated
            "next_year_lo95": float(sel["lo95"].sum()), "next_year_hi95": float(sel["hi95"].sum()),
            "bias_corrected_next_year_total": float(C["forecast_bc"]["forecast"][C["forecast_bc"].index.year == yr].sum()),
            "selectbest_next_year_total": float(C["selectbest"]["forecast"][C["selectbest"].index.year == yr].sum())}
    with open(os.path.join(args.out, "C_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(C["nowcast"], fc.round(0).head(15), json.dumps(meta, indent=2), sep="\n")


if __name__ == "__main__":
    main()
