"""Figures for the paper and README.

    python experiments/make_figures.py   # reads results/, writes paper/figures/
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from invoicecast.data import load_monthly_counts  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
C = {"obs": "#4a4a4a", "final": "#1f5aa6", "nc": "#d1495b", "fc": "#2a9d8f", "band": "#2a9d8f",
     "grey": "#9a9a9a", "sb": "#e9a03b"}


def fig_case(case_dir, data_dir, out):
    obs = load_monthly_counts(os.path.join(data_dir, "synthetic_monthly_counts.csv"))
    truth_p = os.path.join(data_dir, "synthetic_final_counts_ground_truth.csv")
    truth = load_monthly_counts(truth_p) if os.path.exists(truth_p) else None
    fc = pd.read_csv(os.path.join(case_dir, "C_forecast.csv"), index_col=0)
    fc.index = pd.PeriodIndex(fc.index, freq="M")
    nc = pd.read_csv(os.path.join(case_dir, "C_nowcast_fused.csv"), index_col=0)
    nc.index = pd.PeriodIndex(nc.index, freq="M")
    sb = pd.read_csv(os.path.join(case_dir, "C_selectbest_forecast.csv"), index_col=0)
    sb.index = pd.PeriodIndex(sb.index, freq="M")
    t = lambda idx: idx.to_timestamp(how="start")  # noqa: E731
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    if truth is not None:
        tt = truth[truth.index <= fc.index[-1]]
        ax.plot(t(tt.index), tt.values, color=C["grey"], lw=1, ls=":", label="true final (unknown at the time)")
    ax.plot(t(obs.index), obs.values, "o-", color=C["obs"], ms=2, lw=0.8, label="visible on data date")
    ax.errorbar(t(nc.index), nc["nowcast"], yerr=[nc["nowcast"] - nc["lo"], nc["hi"] - nc["nowcast"]],
                fmt="s", color=C["nc"], ms=2.5, lw=0.8, capsize=1.5, label="nowcast (95%)")
    ax.plot(t(nc.index), nc["fused"], "D", color="k", ms=2.2, label="fused estimate")
    ax.fill_between(t(fc.index), fc["lo95"], fc["hi95"], color=C["band"], alpha=0.15, lw=0)
    ax.fill_between(t(fc.index), fc["lo80"], fc["hi80"], color=C["band"], alpha=0.25, lw=0)
    ax.plot(t(fc.index), fc["forecast"], color=C["fc"], lw=1.2, label="DACC forecast (80/95%)")
    ax.plot(t(sb.index), sb["forecast"], color=C["sb"], lw=1, ls="--", label="select-best (drop)")
    ax.set_ylabel("documents per month")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5,
              handlelength=1.6, columnspacing=0.8)
    ax.set_ylim(bottom=min(obs.min(), 2500) * 0.9)
    fig.autofmt_xdate()
    fig.savefig(os.path.join(out, "fig_case_forecast.pdf"))
    fig.savefig(os.path.join(out, "fig_case_forecast.png"))
    plt.close(fig)


def fig_delay(case_dir, out):
    cp = pd.read_csv(os.path.join(case_dir, "cumulative_paths.csv"))
    nc = pd.read_csv(os.path.join(case_dir, "nowcast_table.csv"), index_col=0)
    meta = json.load(open(os.path.join(case_dir, "C_meta.json")))
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    for m, g in cp.groupby("month"):
        g = g.sort_values("lag")
        if g["lag"].min() > 0 or len(g) < 4:
            continue
        fin = nc.loc[m, "nowcast"] if m in nc.index else g["cum"].max()
        ax.plot(g["lag"], g["cum"] / fin, lw=0.9, alpha=0.8, label=m)
    d = np.linspace(-35, 90, 200)
    ax.plot(d, 1 / (1 + np.exp(-(d - meta["delay_mu"]) / meta["delay_scale"])), "k--", lw=1, label="logistic fit")
    ax.axvline(0, color=C["grey"], lw=0.6)
    ax.set_xlabel("days after month end")
    ax.set_ylabel("share of final count uploaded")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.savefig(os.path.join(out, "fig_delay_curves.pdf"))
    fig.savefig(os.path.join(out, "fig_delay_curves.png"))
    plt.close(fig)


MAIN = ["COMB4-SP (fused)", "SimPrior (fused)", "COMB3 (fused)", "COMB3 (nowcast)", "COMB3 (oracle)", "COMB3 (drop)", "COMB3 (raw)", "COMB4 (fused)",
        "SelectBest (drop)", "theta (drop)", "ets_damped (drop)", "loglinear (drop)", "sarima (drop)",
        "gbm (drop)", "seasonal_growth (drop)", "snaive (drop)"]


def fig_sim(sim_dir, out):
    long = pd.read_csv(os.path.join(sim_dir, "simulation_long.csv"))
    long = long[long.method.isin(MAIN)]
    rng = np.random.default_rng(0)
    rows = []
    for m, g in long.groupby("method"):
        v = g["mase"].values
        bs = [rng.choice(v, len(v)).mean() for _ in range(1000)]
        rows.append((m, v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    r = pd.DataFrame(rows, columns=["m", "mean", "lo", "hi"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    cols = [C["fc"] if "fused" in m else ("#7b5ea7" if "oracle" in m else (C["nc"] if "nowcast" in m or "raw" in m
            else (C["sb"] if "SelectBest" in m else C["grey"]))) for m in r["m"]]
    r["m"] = r["m"].replace({"COMB4-SP (fused)": "DACC+ (fused)", "COMB3 (fused)": "DACC (fused)"})
    ax.barh(r["m"], r["mean"], xerr=[r["mean"] - r["lo"], r["hi"] - r["mean"]], color=cols, height=0.65,
            error_kw={"lw": 0.7, "capsize": 1.5})
    ax.set_xlabel("mean MASE over 400 series (95% bootstrap CI)")
    ax.tick_params(axis="y", labelsize=7)
    fig.savefig(os.path.join(out, "fig_sim_mase.pdf"))
    fig.savefig(os.path.join(out, "fig_sim_mase.png"))
    plt.close(fig)

    hcols = [c for c in long.columns if c.startswith("ape_h")]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for m, st in (("COMB4-SP (fused)", "-"), ("COMB3 (fused)", (0, (5, 1))), ("COMB3 (drop)", "--"), ("COMB3 (raw)", ":"),
                  ("SelectBest (drop)", "-."), ("COMB3 (oracle)", (0, (1, 1)))):
        v = long[long.method == m][hcols].mean()
        ax.plot(range(1, len(hcols) + 1), v.values, ls=st, marker="o", ms=2.5, lw=1, label=m)
    ax.set_xlabel("horizon (months after the data date)")
    ax.set_ylabel("MAPE (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(out, "fig_sim_horizon.pdf"))
    fig.savefig(os.path.join(out, "fig_sim_horizon.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", default=os.path.join(HERE, "..", "results", "case_study"))
    ap.add_argument("--sim-dir", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "paper", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_case(a.case_dir, a.data_dir, a.out)
    fig_delay(a.case_dir, a.out)
    if os.path.exists(os.path.join(a.sim_dir, "simulation_long.csv")):
        fig_sim(a.sim_dir, a.out)
    print("figures written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
