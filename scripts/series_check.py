"""Plate-series consistency of candidate shifts: is the event seen simultaneously by independent telescopes?

For each candidate (star, window [t0, t1)) the residuals of good detections against the hierarchical null,
r = m - mu0, are split by plate series. Per series: shift = mean(r | in window) - mean(r | same series, within
max(T, 5) yr outside the window), with standard errors from the scatter. A real change of the star moves all
series together (chi2 of the shifts about their weighted mean is ~ dof; several series significant on their
own). A calibration, blending or series-specific artefact shows up in one series only.

Usage: python scripts/series_check.py <candidates.csv> <data_dir> <hm_dir> <out.csv> [--top 30]
"""
import argparse

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import chi2

from dasch_century import hiermodel as hm


def residuals(table, prefix):
    df = hm.select_rows(pd.read_parquet(table))
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    mu0, _ = (np.asarray(x) for x in hm.mu_sigma(p, d))
    df = df.assign(mu0=mu0, r=df.m - mu0)
    return df


def check(df, star, t0, t1, min_n=4):
    T = t1 - t0
    pad = max(T, 5.0)
    s = df[(df.star == star) & (df.cens == 0)]
    inn = s[(s.year >= t0) & (s.year < t1)]
    out = s[((s.year >= t0 - pad) & (s.year < t0)) | ((s.year >= t1) & (s.year < t1 + pad))]
    rows = []
    for ser, g in inn.groupby("series"):
        o = out[out.series == ser]
        if len(g) < min_n or len(o) < min_n:
            continue
        d = g.r.mean() - o.r.mean()
        se = np.sqrt(g.r.var(ddof=1) / len(g) + o.r.var(ddof=1) / len(o))
        rows.append(dict(series=ser, n_in=len(g), n_out=len(o), shift=d, se=se))
    R = pd.DataFrame(rows)
    flagged = float(np.mean(inn.aflags.fillna(0).values > 0)) if len(inn) else np.nan
    if len(R) == 0:
        return dict(n_series=0, frac_flagged_in=flagged), R
    w = 1 / R.se ** 2
    mean = float((w * R["shift"]).sum() / w.sum())
    c2 = float((w * (R["shift"] - mean) ** 2).sum())
    return dict(n_series=len(R), shift_wmean=mean, shift_wse=float(w.sum() ** -0.5),
                n_series_2sig_same_sign=int(((R["shift"] / R.se > 2) if mean > 0 else (R["shift"] / R.se < -2)).sum()),
                chi2_homog=c2, p_homog=float(chi2.sf(c2, max(len(R) - 1, 1))) if len(R) > 1 else np.nan,
                frac_flagged_in=flagged), R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("data_dir")
    ap.add_argument("hm_dir")
    ap.add_argument("out")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--unflagged", action="store_true", help="only candidates without quality flags")
    o = ap.parse_args()
    C = pd.read_csv(o.candidates)
    if o.unflagged:
        C = C[C.flag.isna() | (C.flag == "")]
    C = C.head(o.top)
    res, cache = [], {}
    for _, c in C.iterrows():
        if c.fname not in cache:
            cache = {c.fname: residuals(f"{o.data_dir}/{c.fname}.parquet", f"{o.hm_dir}/{c.fname}")}
        summ, R = check(cache[c.fname], c.sid, c.t0, c.t1)
        res.append(dict(star=c.star, fname=c.fname, t0=c.t0, t1=c.t1, D=c.D, S_clean=c.S_clean, **summ))
        if len(R):
            print(f"{c.star} {c.t0:.1f}-{c.t1:.1f} D={c.D:+.2f}:  " + "  ".join(
                f"{r.series}:{r['shift']:+.2f}+-{r.se:.2f}(n={r.n_in})" for _, r in R.iterrows()), flush=True)
    out = pd.DataFrame(res)
    out.to_csv(o.out, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
