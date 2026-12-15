"""Recompute the simultaneity statistic and the verdict for an existing vet table (series_check output) without
redoing the other tests. Usage: python scripts/rebimodal.py <vet.csv> <data_dir> <hm_dir> [<out.csv>]"""
import sys

import numpy as np
import pandas as pd

import series_check as sc

V = pd.read_csv(sys.argv[1]); cache = {}
mix = {}
for i, c in V.sort_values("fname").iterrows():
    if c.fname not in cache:
        cache = {c.fname: sc.residuals(f"{sys.argv[2]}/{c.fname}.parquet", f"{sys.argv[3]}/{c.fname}")}
    df = cache[c.fname]
    sid = c.sid if "sid" in V else c.star.split(":", 1)[1]
    s = df[(df.star == sid) & (df.cens == 0)]
    w = (s.year >= c.t0) & (s.year < c.t1)
    mix[i] = sc.simultaneity(s, w, c.D)["bm_mixed_frac"] if len(s) and w.any() else np.nan
V["bm_mixed_frac"] = pd.Series(mix)
old = V.verdict.copy()
V["verdict"] = [sc.verdict(r) for _, r in V.iterrows()]
V.to_csv(sys.argv[4] if len(sys.argv) > 4 else sys.argv[1], index=False)
ch = V[old != V.verdict]
print(f"{len(ch)} verdicts changed"); print(pd.DataFrame({"star": ch.star, "t0": ch.t0, "t1": ch.t1, "D": ch.D.round(2),
      "mixed": ch.bm_mixed_frac.round(2), "old": old[ch.index], "new": ch.verdict}).to_string(index=False))
