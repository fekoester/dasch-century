"""Injection-recovery by event shape: joint box fit vs MAE learned null (and its leak-free variant).

Usage: python scripts/shape_figures.py <search_dir> <hm_dir> <outdir> [--models "":MAE nl_:MAE-noleak]
Files: <search_dir>/<f>_<tag>_{truth,joint}.csv (tag 'inj' for boxes, else the shape name),
<search_dir>/<model><f>_<tag>_stars.csv, <search_dir>/<model>heldout_stars.csv, <hm_dir>/<f>_joint_null.csv.
Thresholds: 99% quantile of each statistic over the real stars of the same field.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "figure.dpi": 150})
FIELDS = ("f330p30", "f110p35")
SHAPES = (("inj", "box"), ("asym", "asymmetric dip"), ("ramp", "ramp + plateau"), ("periodic", "recurring eclipses"))
N_DENSE, Q = 10, 0.99


def bare(s):
    return s.split(":", 1)[1] if ":" in str(s) else str(s)


def table(sdir, hdir, models):
    rows = []
    for f in FIELDS:
        jn = pd.read_csv(f"{hdir}/{f}_joint_null.csv")
        thr = {"joint": np.quantile(jn.Lambda_joint, Q)}
        for mp, _ in models:
            real = pd.read_csv(f"{sdir}/{mp}heldout_stars.csv")
            real = real[real.star.map(bare).isin(jn.star.astype(str))]
            thr[mp] = np.quantile(real.S_max, Q)
        for tag, _ in SHAPES:
            tp = f"{sdir}/{f}_{tag}_truth.csv"
            if not (os.path.exists(tp) and os.path.exists(f"{sdir}/{f}_{tag}_joint.csv")):
                continue                                       # run not finished
            tr = pd.read_csv(tp)
            tr["sid"] = tr.star.astype(str)
            ji = pd.read_csv(f"{sdir}/{f}_{tag}_joint.csv")
            tr["det_joint"] = tr.sid.map(ji.set_index(ji.star.astype(str)).Lambda_joint) > thr["joint"]
            for mp, _ in models:
                p = f"{sdir}/{mp}{f}_{tag}_stars.csv"
                if os.path.exists(p):
                    mi = pd.read_csv(p)
                    tr[f"det_{mp}"] = tr.sid.map(mi.set_index(mi.star.map(bare)).S_max) > thr[mp]
            core = tr.n_good_core if "n_good_core" in tr else tr.n_good_in
            tr["dense"] = core >= N_DENSE
            tr["tag"], tr["field"] = tag, f
            rows.append(tr)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sdir")
    ap.add_argument("hdir")
    ap.add_argument("outdir")
    ap.add_argument("--models", nargs="+", default=[":MAE"])
    o = ap.parse_args()
    models = [tuple(m.split(":", 1)) for m in o.models]
    T = table(o.sdir, o.hdir, models)
    T.to_csv(f"{o.sdir}/shape_recovery.csv", index=False)
    cols = ["det_joint"] + [f"det_{mp}" for mp, _ in models if f"det_{mp}" in T]
    D = T[T.dense]
    print(f"completeness at the field's {Q:.0%} threshold, injections with >= {N_DENSE} detections in the event core")
    print(D.groupby("tag")[cols].mean().round(2).assign(n=D.groupby("tag").size()).to_string())
    for mp, name in models:
        c = f"det_{mp}"
        if c in D:
            print(f"{name}: only-MAE / only-joint per shape:",
                  {t: (int((g[c].astype(bool) & ~g.det_joint).sum()), int((~g[c].astype(bool) & g.det_joint).sum()))
                   for t, g in D[D[c].notna()].groupby("tag")})

    fig, axs = plt.subplots(1, len(SHAPES), figsize=(13, 3.6), constrained_layout=True, sharey=True)
    bins = [0.1, 0.15, 0.25, 0.4, 0.7, 1.5]
    xm = np.sqrt(np.array(bins[:-1]) * np.array(bins[1:]))
    for ax, (tag, title) in zip(axs, SHAPES):
        g = D[D.tag == tag]
        if len(g) == 0:
            ax.set_visible(False)
            continue
        gg = g.groupby(pd.cut(g.D_true, bins), observed=False)
        ax.plot(xm, gg.det_joint.mean(), "o-", color=ORANGE, ms=4, lw=1.6, label="joint box fit")
        for (mp, name), c in zip(models, (BLUE, AQUA, "#8e44ad")):
            if f"det_{mp}" in g:
                ax.plot(xm, gg[f"det_{mp}"].mean(), "o-", color=c, ms=4, lw=1.6, label=name)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("injected depth [mag]")
        ax.set_title(f"{title} (n={len(g)})")
    axs[0].set_ylabel(f"completeness at field {Q:.0%} threshold")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.savefig(f"{o.outdir}/fig_shapes.png")
    print("written", f"{o.outdir}/fig_shapes.png")


if __name__ == "__main__":
    main()
