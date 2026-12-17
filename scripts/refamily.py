"""Add n_families_2sig (series grouped into instrument families, series_check.FAMILY) to an existing vet table
and re-apply the verdict, without redoing the other tests. Only rows whose verdict depends on it (several
series significant) are recomputed.
Usage: python scripts/refamily.py <vet.csv> <data_dir> <hm_dir> [<out.csv>]"""
import sys

import numpy as np
import pandas as pd

import series_check as sc

V = pd.read_csv(sys.argv[1]); cache = {}
nf = {}
todo = V[V.get("n_series_2sig_same_sign", pd.Series(0, index=V.index)).fillna(0) >= 2]
for i, c in todo.sort_values("fname").iterrows():
    if c.fname not in cache:
        cache = {c.fname: sc.residuals(f"{sys.argv[2]}/{c.fname}.parquet", f"{sys.argv[3]}/{c.fname}")}
    sid = c.sid if "sid" in V else c.star.split(":", 1)[1]
    st, R = sc.check(cache[c.fname], sid, c.t0, c.t1)
    nf[i] = st.get("n_families_2sig", 0)
V["n_families_2sig"] = pd.Series(nf, dtype=float)
old = V.verdict.copy()
V["verdict"] = [sc.verdict(r) for _, r in V.iterrows()]
V.to_csv(sys.argv[4] if len(sys.argv) > 4 else sys.argv[1], index=False)
ch = V[old != V.verdict]
print(f"{len(todo)} rows recomputed, {len(ch)} verdicts changed")
print(pd.DataFrame({"star": ch.star, "fname": ch.fname, "t0": ch.t0, "t1": ch.t1, "D": ch.D.round(2),
                    "old": old[ch.index], "new": ch.verdict}).to_string(index=False))
