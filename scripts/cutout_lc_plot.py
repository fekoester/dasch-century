"""Yearly light curve of the target from cutout_phot.py output: own photometry vs DASCH pipeline,
series-relative (each series referenced to its own out-of-window median), with the comparison-star
spread as a control. Only series with >= MIN_OUT baseline plates are used.

Usage: python scripts/cutout_lc_plot.py PHOT.csv OUT.png TITLE [--out 1912 1926 1939 1952]
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MIN_OUT = 10

ap = argparse.ArgumentParser()
ap.add_argument("phot"); ap.add_argument("out"); ap.add_argument("title")
ap.add_argument("--out-win", type=float, nargs=4, default=[1912, 1926, 1939, 1952])
a = ap.parse_args()
w = a.out_win
d = pd.read_csv(a.phot)
d = d[d.fit_sd < 0.35]
cc = [c for c in d.columns if c.startswith("c1")]
parts, used = [], []
for s, x in d.groupby("series"):
    x = x.copy()
    o = x[((x.yr > w[0]) & (x.yr < w[1])) | ((x.yr > w[2]) & (x.yr < w[3]))]
    if len(o) < MIN_OUT:
        continue
    used.append(f"{s}({len(x)})")
    for c in cc + ["m_cal", "dasch_mag"]:
        x[c] = x[c] - o[c].median()
    parts.append(x)
A = pd.concat(parts)
A["yb"] = np.floor(A.yr)
g = A.groupby("yb")
n = g.m_cal.count()
keep = n >= 4
fig, ax = plt.subplots(figsize=(9, 4))
cm = g[cc].median()[keep]
ax.fill_between(cm.index + 0.5, cm.quantile(0.1, axis=1), cm.quantile(0.9, axis=1), color="0.85",
                label=f"{len(cc)} comparison stars, own photometry (10–90%)")
for col, off, mk, colr, lab in [("dasch_mag", -0.12, "s", "#7a7a7a", "DASCH pipeline mag"),
                                ("m_cal", 0.12, "o", "#2a6fdb", "own cutout photometry")]:
    m = g[col].median()[keep]
    e = (1.2533 * g[col].std() / np.sqrt(n))[keep]
    ax.errorbar(m.index + 0.5 + off, m, e, fmt=mk, ms=4.5, color=colr, label=lab, capsize=0)
ax.axhline(0, color="0.5", lw=0.8)
ax.invert_yaxis()
ax.set_xlabel("year")
ax.set_ylabel(f"Δmag vs {w[0]:.0f}–{w[1]:.0f} & {w[2]:.0f}–{w[3]:.0f}  (fainter ↓)")
ax.set_title(f"{a.title}: yearly medians (≥4 plates), series " + ", ".join(used), fontsize=9)
ax.legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(a.out, dpi=130)
print(pd.DataFrame({"n": n, "cut": g.m_cal.median(), "dasch": g.dasch_mag.median()})[keep].round(2).T.to_string())
