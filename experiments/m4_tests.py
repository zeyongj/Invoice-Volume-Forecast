"""Paired tests and per-category OWA for the M4 run (reads results/m4/m4_long.csv.gz)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

d = os.path.join(os.path.dirname(__file__), "..", "results", "m4")
f = os.path.join(d, "m4_long.csv.gz")
long = pd.read_csv(f if os.path.exists(f) else os.path.join(d, "m4_long.csv"))
sm = long.pivot(index="id", columns="method", values="smape")
ms = long.pivot(index="id", columns="method", values="mase")
cat = long.drop_duplicates("id").set_index("id")["category"]


def owa(ids):
    a, b = sm.loc[ids].mean(), ms.loc[ids].mean()
    return 0.5 * (a / a["Naive2"] + b / b["Naive2"])


rows = []
for c in ["All"] + sorted(cat.unique()):
    ids = sm.index if c == "All" else cat[cat == c].index
    o = owa(ids)
    o["n"] = len(ids)
    o.name = c
    rows.append(o)
pd.DataFrame(rows).round(4).to_csv(os.path.join(d, "m4_owa_by_category.csv"))

tests = []
for a, b in [("DACC+", "DACC"), ("DACC+", "Theta"), ("DACC+", "Comb"), ("DACC", "Theta"),
             ("DACC+", "ets_damped"), ("simprior", "Naive2"), ("simprior", "Theta")]:
    for metric, tab in (("sMAPE", sm), ("MASE", ms)):
        x, y = tab[a], tab[b]
        tests.append({"a": a, "b": b, "metric": metric, "mean_a": x.mean(), "mean_b": y.mean(),
                      "rel_change_%": 100 * (x.mean() / y.mean() - 1),
                      "win_rate_a": float((x < y).mean()), "wilcoxon_p": float(wilcoxon(x, y).pvalue)})
t = pd.DataFrame(tests)
t.to_csv(os.path.join(d, "m4_tests.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string())
print(t.round(4).to_string())
