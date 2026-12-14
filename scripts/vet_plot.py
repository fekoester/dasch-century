"""Vetting panels: residual light curves (m - hierarchical null) of candidates, coloured by plate series, with the
candidate window shaded. A real change moves every series at once; a blend gives two levels at the same time.

Usage: python scripts/vet_plot.py <series.csv> <data_dir> <hm_dir> <out.png> --stars <star>... [--title ...]
<series.csv> is the output of series_check.py (gives field, window and D of each star).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from series_check import residuals

INK2, GRID, CONTEXT = "#666666", "#e6e6e6", "#b3b3b3"
# fixed categorical order; series beyond the 6 most populous of a star are drawn in grey
CAT = ["#257de0", "#f47230", "#2a9d8f", "#8e44ad", "#c0392b", "#7f8c8d"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 8, "figure.dpi": 150})


def panel(ax, df, sid, row, zoom):
    s = df[(df.star == sid) & (df.cens == 0)]
    top = s.series.value_counts().index[:len(CAT)]   # colour follows the series, the same in both panels
    T = row.t1 - row.t0
    lo, hi = (max(row.t0 - max(3 * T, 10), 1885), min(row.t1 + max(3 * T, 10), 1990)) if zoom else (1885, 1990)
    s = s[(s.year >= lo) & (s.year < hi)]
    other = s[~s.series.isin(top)]
    ax.plot(other.year, other.r, ".", color=CONTEXT, ms=2.5, label="other series")
    for c, ser in zip(CAT, top):
        g = s[s.series == ser]
        if not len(g):
            continue
        ax.plot(g.year, g.r, ".", color=c, ms=2.5, label=ser)
    ax.axvspan(row.t0, row.t1, color="#257de0", alpha=0.08, lw=0)
    q = np.nanpercentile(s.r, [1, 99]) if len(s) else (-1, 1)
    ax.set_ylim(max(q[1], row.D) + 0.3, min(q[0], row.D) - 0.3)
    ax.set_xlim(lo, hi)
    ax.legend(fontsize=5, ncol=4, loc="lower left", markerscale=2, handletextpad=0.1, columnspacing=0.5)
    ax.set_title(f"{row.star} [{row.fname}]\n{row.t0:.1f}-{row.t1:.1f}  D={row.D:+.2f}  S={row.S_clean:.1f}",
                 fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series")
    ap.add_argument("data_dir")
    ap.add_argument("hm_dir")
    ap.add_argument("out")
    ap.add_argument("--stars", nargs="+", required=True)
    ap.add_argument("--title", default="Candidate vetting: residuals by plate series (brighter up)")
    o = ap.parse_args()
    S = pd.read_csv(o.series).set_index("star")
    n = len(o.stars)
    fig, axs = plt.subplots(n, 2, figsize=(10, 2.3 * n), constrained_layout=True, squeeze=False,
                            gridspec_kw=dict(width_ratios=[2, 1]))
    cache = {}
    for k, st in enumerate(o.stars):
        row = S.loc[st]
        row = row.assign(star=st) if hasattr(row, "assign") else row
        row = pd.Series(dict(row, star=st))
        if row.fname not in cache:
            cache = {row.fname: residuals(f"{o.data_dir}/{row.fname}.parquet", f"{o.hm_dir}/{row.fname}")}
        sid = st.split(":", 1)[1]
        panel(axs[k, 0], cache[row.fname], sid, row, zoom=False)
        panel(axs[k, 1], cache[row.fname], sid, row, zoom=True)
        axs[k, 0].set_ylabel("m - null [mag]")
    fig.suptitle(o.title, fontsize=10)
    fig.savefig(o.out)
    print("written", o.out)


if __name__ == "__main__":
    main()
