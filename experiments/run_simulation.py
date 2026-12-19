"""Monte Carlo study on synthetic short monthly series with reporting delays.

Each replicate draws a random series (trend with a growth change, seasonality,
business-day effect, noise) and a random upload-delay process, cuts it at a
forecast origin ``as_of_lag`` days after the last training month ends, and
scores every method on the next ``H`` true monthly totals.

Usage:  python experiments/run_simulation.py --n 300 --jobs 4
Outputs: results/simulation_long.csv, results/simulation_summary.csv,
         results/simulation_tests.csv
"""
from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from invoicecast.data import DelayModel, SyntheticConfig, business_days, simulate_final, simulate_reporting  # noqa: E402
from invoicecast.evaluation import interval_score, mase_scale  # noqa: E402
from invoicecast.forecaster import DelayAwareForecaster, SelectBestForecaster, mature_only  # noqa: E402
from invoicecast.models import BASE_MODELS, safe_forecast  # noqa: E402
from invoicecast.nowcast import ChainLadderNowcaster  # noqa: E402

T_TRAIN = 34      # months up to and including the forecast origin month
H = 6             # horizon scored
AS_OF_LAG = 24    # data pulled this many days after the origin month ends
BD = business_days(pd.period_range("2019-01", "2027-12", freq="M"))
COMB3 = ("ets_damped", "theta", "loglinear")
COMB4 = ("ets_damped", "theta", "sarima", "loglinear")
COMB_SP = ("ets_damped", "theta", "simprior")            # log-linear member replaced by SimPrior
COMB4_SP = ("ets_damped", "theta", "loglinear", "simprior")
SCENARIO = {"name": "main"}


def draw_config(rng: np.random.Generator, seed: int) -> SyntheticConfig:
    if SCENARIO["name"] == "shifted":
        # robustness check: persistent noise, richer seasonality, faster uploads, stronger slowdowns
        return SyntheticConfig(
            start=f"{int(rng.integers(2019, 2022))}-{int(rng.integers(1, 13)):02d}",
            n_months=T_TRAIN + H,
            base_level=float(np.exp(rng.uniform(np.log(800), np.log(20000)))),
            growth_start=rng.uniform(0.05, 0.25), growth_end=rng.uniform(-0.10, 0.08),
            break_frac=rng.uniform(0.3, 1.0), break_width=rng.uniform(0.5, 3.0),
            season_amp=rng.uniform(0.04, 0.12), harmonics=3, noise_ar=rng.uniform(0.2, 0.6),
            bday_elasticity=rng.uniform(0.0, 0.8), noise_sd=rng.uniform(0.02, 0.05),
            delay=DelayModel(mu=rng.uniform(-15, 5), scale=rng.uniform(5, 14),
                             mu_sd=rng.uniform(2, 10), scale_sd=0.25),
            seed=seed)
    return SyntheticConfig(
        start=f"{int(rng.integers(2019, 2022))}-{int(rng.integers(1, 13)):02d}",
        n_months=T_TRAIN + H,
        base_level=float(np.exp(rng.uniform(np.log(800), np.log(20000)))),
        growth_start=rng.uniform(0.0, 0.20),
        growth_end=rng.uniform(-0.06, 0.12),
        break_frac=rng.uniform(0.45, 1.0),
        break_width=rng.uniform(1.0, 4.0),
        season_amp=rng.uniform(0.01, 0.08),
        bday_elasticity=rng.uniform(0.0, 0.8),
        noise_sd=rng.uniform(0.02, 0.06),
        delay=DelayModel(mu=rng.uniform(-6, 10), scale=rng.uniform(5, 14),
                         mu_sd=rng.uniform(2, 10), scale_sd=0.25),
        seed=seed,
    )


def one(seed: int) -> list[dict]:
    rng = np.random.default_rng(10_000 + seed)
    cfg = draw_config(rng, seed)
    final = simulate_final(cfg, rng)
    train_final, test = final.iloc[:T_TRAIN], final.iloc[T_TRAIN:]
    as_of = train_final.index[-1].end_time.normalize() + pd.Timedelta(days=AS_OF_LAG)
    rep = simulate_reporting(train_final, as_of, cfg.delay, rng, detailed_last=6)
    obs, batches = rep["observed"], rep["batches"]
    target_idx = test.index
    scale = mase_scale(mature_only(obs, as_of).values)
    out = []

    def record(name, fc: pd.DataFrame | pd.Series, lo=None, hi=None, extra=None):
        f = (fc["forecast"] if isinstance(fc, pd.DataFrame) else fc).reindex(target_idx).values
        a = test.values
        row = dict(seed=seed, method=name,
                   mase=np.mean(np.abs(a - f)) / scale,
                   smape=200 * np.mean(np.abs(a - f) / (np.abs(a) + np.abs(f))),
                   bias=100 * np.mean((f - a) / a))
        for k in range(H):
            row[f"ape_h{k + 1}"] = 100 * abs(f[k] - a[k]) / a[k]
        if isinstance(fc, pd.DataFrame):
            for lvl, alpha in ((80, 0.2), (95, 0.05)):
                if f"lo{lvl}" in fc:
                    lo_ = fc[f"lo{lvl}"].reindex(target_idx).values
                    hi_ = fc[f"hi{lvl}"].reindex(target_idx).values
                    row[f"cov{lvl}"] = np.mean((a >= lo_) & (a <= hi_))
                    row[f"is{lvl}"] = interval_score(a, lo_, hi_, alpha) / scale
                    row[f"width{lvl}"] = np.mean((hi_ - lo_) / f)
                    for k in range(H):
                        row[f"cov{lvl}_h{k + 1}"] = float(lo_[k] <= a[k] <= hi_[k])
        row.update(extra or {})
        out.append(row)

    # ---- how far ahead each strategy must forecast to reach the same targets
    def horizon_for(y):
        return int((target_idx[-1] - y.index[-1]).n)

    # ---- incumbent: drop immature months, pick the best back-tested model
    sb = SelectBestForecaster().fit(obs, as_of)
    record("SelectBest (drop)", sb.predict(horizon_for(sb.y_)), extra={"choice": sb.choice_})

    # ---- single models on mature data
    y_drop = mature_only(obs, as_of)
    for name, mdl in BASE_MODELS.items():
        if name == "simprior":
            continue
        hh = horizon_for(y_drop)
        f = pd.Series(safe_forecast(mdl, y_drop, hh, BD),
                      index=pd.period_range(y_drop.index[-1] + 1, periods=hh, freq="M"))
        record(f"{name} (drop)", f)

    # ---- combinations under four treatments of the incomplete months
    oracle = lambda o, a: train_final.reindex(o.index)  # noqa: E731
    nowcasts = {"drop": "drop", "raw": "raw", "nowcast": "chainladder", "fused": "fused", "oracle": oracle}
    for name in ("simprior",):
        hh = horizon_for(y_drop)
        f = pd.Series(safe_forecast(BASE_MODELS[name], y_drop, hh, BD),
                      index=pd.period_range(y_drop.index[-1] + 1, periods=hh, freq="M"))
        record(f"{name} (drop)", f)
    for members, tag in ((COMB3, "COMB3"), (COMB4, "COMB4"), (COMB_SP, "COMB-SP"), (COMB4_SP, "COMB4-SP"),
                         (("simprior",), "SimPrior")):
        for nk, nv in nowcasts.items():
            if tag != "COMB3" and nk not in ("fused", "drop"):
                continue
            if tag in ("COMB4-SP", "SimPrior") and nk == "drop":
                continue
            m = DelayAwareForecaster(members=members, nowcast=nv,
                                     nowcaster=ChainLadderNowcaster(n_boot=200, seed=seed))
            m.fit(obs, as_of, batches, BD)
            fc = m.predict(horizon_for(m.y_))
            record(f"{tag} ({nk})", fc)
            if tag == "COMB3" and nk == "fused":
                m.bias_correct = True
                record("COMB3 (fused, bias-corrected)", m.predict(horizon_for(m.y_)))
                m.bias_correct = False
                # constant-width band from 1-step back-test errors (the spreadsheet practice)
                e1 = m.calib_.loc[m.calib_.h == 1, "e"]
                s1 = float(np.sqrt(np.mean(e1 ** 2))) if len(e1) else 0.05
                cb = fc[["forecast"]].copy()
                for lvl, z in ((80, 1.2816), (95, 1.96)):
                    cb[f"lo{lvl}"] = cb["forecast"] * np.exp(-z * s1)
                    cb[f"hi{lvl}"] = cb["forecast"] * np.exp(z * s1)
                record("COMB3 (fused) + constant band", cb)
    # ---- nowcast accuracy itself
    nc = ChainLadderNowcaster(n_boot=200, seed=seed).fit_predict(obs, batches, as_of).table
    last = nc.tail(3)
    for i, (mth, r) in enumerate(last.iterrows()):
        out.append(dict(seed=seed, method=f"nowcast_month_{3 - i}",
                        ape_nowcast=100 * abs(r.nowcast / train_final[mth] - 1),
                        ape_raw=100 * abs(r.observed / train_final[mth] - 1),
                        cov95=float(r.lo <= train_final[mth] <= r.hi),
                        cov95_loo=float(abs(np.log(train_final[mth] / r.nowcast)) <= 1.96 * r.log_sd),
                        log_sd=r.log_sd))
    return out


def friedman_and_wilcoxon(long: pd.DataFrame, metric: str = "mase") -> tuple[pd.DataFrame, pd.DataFrame]:
    methods = [m for m in long.method.unique() if not m.startswith("nowcast_month")]
    wide = long[long.method.isin(methods)].pivot_table(index="seed", columns="method", values=metric).dropna()
    ranks = wide.rank(axis=1).mean().sort_values()
    chi, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    ref = "COMB3 (fused)"
    rows = []
    for c in wide.columns:
        if c == ref:
            continue
        w = stats.wilcoxon(wide[ref], wide[c], zero_method="zsplit")
        rows.append((c, float((wide[ref] - wide[c]).median()), float((wide[ref] < wide[c]).mean()), w.pvalue))
    t = pd.DataFrame(rows, columns=["vs_method", "median_diff", "win_rate", "p"]).sort_values("p")
    # Holm correction
    m = len(t)
    t["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * t["p"].values))
    meta = pd.DataFrame({"mean_rank": ranks})
    meta.attrs["friedman"] = (chi, p, wide.shape[0])
    return meta, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--scenario", default="main", choices=["main", "shifted"])
    args = ap.parse_args()
    SCENARIO["name"] = args.scenario
    from invoicecast.simprior import get_simprior
    get_simprior()  # train once (cached on disk) before the workers start
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        res = pool.map(one, range(args.n), chunksize=2)
    long = pd.DataFrame([r for rr in res for r in rr])
    long.to_csv(os.path.join(args.out, "simulation_long.csv"), index=False)
    fc = long[~long.method.str.startswith("nowcast_month")]
    cols = ["mase", "smape", "bias"] + [f"ape_h{k}" for k in range(1, H + 1)] + \
           ["cov80", "cov95", "is80", "is95", "width95"]
    summ = fc.groupby("method")[[c for c in cols if c in fc]].mean()
    meta, tests = friedman_and_wilcoxon(long)
    summ = summ.join(meta).sort_values("mase")
    summ.to_csv(os.path.join(args.out, "simulation_summary.csv"))
    tests.to_csv(os.path.join(args.out, "simulation_tests.csv"), index=False)
    nowc = long[long.method.str.startswith("nowcast_month")].groupby("method")[["ape_nowcast", "ape_raw", "cov95", "cov95_loo", "log_sd"]].mean()
    nowc.to_csv(os.path.join(args.out, "simulation_nowcast.csv"))
    chi, p, n = meta.attrs["friedman"]
    with open(os.path.join(args.out, "simulation_friedman.txt"), "w") as fh:
        fh.write(f"Friedman chi2={chi:.2f}, p={p:.3g}, series={n}\n")
    pd.set_option("display.width", 200)
    print(summ.round(3))
    print(tests.round(4))
    print(nowc.round(3))
    print(f"Friedman chi2={chi:.1f} p={p:.2g} n={n}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
