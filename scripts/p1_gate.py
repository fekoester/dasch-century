"""Phase-1 gate: does the learned null transfer to new fields?

Span-window calibration: fraction of span windows with 2S above the chi2_1 0.95/0.99/0.999 points, per new
field and pooled, against the reference (v4 on its held-out fields). Also the per-field star S_max quantiles.

Usage: python scripts/p1_gate.py <ref_windows.parquet> <new_windows.parquet>...
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

Q = [0.95, 0.99, 0.999]


def tails(w):
    s = 2 * w[w.kind == "span"].S.values
    return [float(np.mean(s > chi2.ppf(q, 1))) for q in Q]


rows = []
ref = pd.read_parquet(sys.argv[1])
rows.append(dict(field="REF " + sys.argv[1].split("/")[-1], n_stars=ref.star.nunique(),
                 **dict(zip(["t05", "t01", "t001"], tails(ref)))))
allw = []
for p in sys.argv[2:]:
    w = pd.read_parquet(p)
    allw.append(w)
    sm = w.groupby("star").S.max()
    rows.append(dict(field=p.split("/")[-1].replace("_windows.parquet", ""), n_stars=w.star.nunique(),
                     **dict(zip(["t05", "t01", "t001"], tails(w))), Smax_q50=sm.median(), Smax_q99=sm.quantile(0.99)))
if allw:
    W = pd.concat(allw)
    rows.append(dict(field="NEW pooled", n_stars=W.star.nunique(), **dict(zip(["t05", "t01", "t001"], tails(W)))))
print("nominal tail fractions: 0.05 / 0.01 / 0.001")
print(pd.DataFrame(rows).round(4).to_string(index=False))
