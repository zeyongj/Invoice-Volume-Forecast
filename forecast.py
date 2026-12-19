"""Forecast monthly volumes from your own CSV files.

    python forecast.py --counts data/synthetic_monthly_counts.csv \\
                       --batches data/synthetic_upload_batches.csv \\
                       --as-of 2023-11-24 --until 2024-12

counts.csv  : month,count                       (one row per month, YYYY-MM)
batches.csv : month,invoices,upload_start,upload_end
              (optional; lets the tool estimate incomplete recent months
               instead of ignoring them)
"""
from __future__ import annotations

import argparse

import pandas as pd

from invoicecast import (DelayAwareForecaster, business_days, load_monthly_counts,
                         load_upload_batches)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--batches", default=None)
    ap.add_argument("--as-of", required=True, help="date the counts were pulled, YYYY-MM-DD")
    ap.add_argument("--until", default=None, help="last month to forecast (default: December next year)")
    ap.add_argument("--country", default="CA", help="holiday calendar for business days (ISO code)")
    ap.add_argument("--subdiv", default=None, help="province/state code for holidays, e.g. ON")
    ap.add_argument("--out", default="forecast.csv")
    a = ap.parse_args()

    obs = load_monthly_counts(a.counts)
    as_of = pd.Timestamp(a.as_of)
    batches = load_upload_batches(a.batches) if a.batches else None
    bd = business_days(pd.period_range(obs.index.min() - 24, obs.index.max() + 36, freq="M"), a.country, a.subdiv)
    m = DelayAwareForecaster(nowcast="fused" if batches is not None else "drop").fit(obs, as_of, batches, bd)
    until = pd.Period(a.until or f"{obs.index[-1].year + 1}-12", "M")
    fc = m.predict(int((until - m.y_.index[-1]).n))
    if m.nowcast_table_ is not None:
        print("Incomplete months (visible -> estimated final):")
        print(m.nowcast_table_[["observed", "nowcast", "model_prior", "weight_nowcast", "fused"]].round(0)
              .assign(weight_nowcast=m.nowcast_table_["weight_nowcast"].round(2)).to_string())
    cols = ["forecast", "lo80", "hi80", "lo95", "hi95"]
    print("\nForecast:")
    print(fc[cols].round(0).to_string())
    for yr, g in fc.groupby(fc.index.year):
        if len(g) == 12:
            print(f"\n{yr} total: {g['forecast'].sum():,.0f}")
    fc[cols].round(1).to_csv(a.out)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
