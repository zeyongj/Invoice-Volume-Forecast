"""Write the synthetic surrogate data set shipped in ``data/``.

The surrogate imitates the *shape* of a real accounts-payable invoice series
(about three years of monthly totals, ~10%/yr growth that slows down near the
end, mild seasonality, documents uploaded over several weeks after each month
ends, and a data pull part-way through the latest month).  Every number is
drawn from the generator in ``invoicecast.data``; none is copied, scaled or
shifted from real data.

    python experiments/make_synthetic_data.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from invoicecast.data import DelayModel, SyntheticConfig, simulate_final, simulate_reporting  # noqa: E402

SEED = 2024
OUT = os.path.join(HERE, "..", "data")


def main():
    cfg = SyntheticConfig(start="2021-01", n_months=35 + 13, base_level=5200.0, growth_start=0.13,
                          growth_end=0.02, break_frac=0.62, break_width=2.5, season_amp=0.035,
                          bday_elasticity=0.3, noise_sd=0.03,
                          delay=DelayModel(mu=-3.0, scale=10.0, mu_sd=6.0, scale_sd=0.25), seed=SEED)
    rng = np.random.default_rng(SEED)
    final = simulate_final(cfg, rng)
    hist = final.iloc[:35]                      # 2021-01 .. 2023-11
    as_of = pd.Timestamp("2023-11-24")          # pulled before the last month ends
    rep = simulate_reporting(hist, as_of, cfg.delay, rng, detailed_last=5)
    # older months: keep a few small "late" batches, like a real upload log
    late = []
    for p in hist.index[-11:-5]:
        n_late = int(max(0, hist[p] - rep["observed"][p] + rng.poisson(30)))
        if n_late:
            s = p.end_time.normalize() + pd.Timedelta(days=int(rng.integers(40, 120)))
            late.append((p, n_late, s, s + pd.Timedelta(days=int(rng.integers(5, 25)))))
    late = pd.DataFrame(late, columns=["month", "invoices", "upload_start", "upload_end"])
    late = late[late["upload_end"] <= as_of]
    batches = pd.concat([late, rep["batches"]], ignore_index=True).sort_values(["month", "upload_start"])
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame({"month": rep["observed"].index.astype(str), "count": rep["observed"].astype(int).values}) \
        .to_csv(os.path.join(OUT, "synthetic_monthly_counts.csv"), index=False)
    b = batches.copy()
    b["month"] = b["month"].astype(str)
    b["upload_start"] = pd.to_datetime(b["upload_start"]).dt.date
    b["upload_end"] = pd.to_datetime(b["upload_end"]).dt.date
    b.to_csv(os.path.join(OUT, "synthetic_upload_batches.csv"), index=False)
    pd.DataFrame({"month": final.index.astype(str), "count": final.astype(int).values}) \
        .to_csv(os.path.join(OUT, "synthetic_final_counts_ground_truth.csv"), index=False)
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump({"as_of": str(as_of.date()), "seed": SEED, "generator": "invoicecast.data.simulate_final",
                   "note": "synthetic; ground truth runs 12 months past the as-of date for evaluation"}, fh, indent=2)
    print(rep["observed"].tail(4), batches.tail(), sep="\n")


if __name__ == "__main__":
    main()
