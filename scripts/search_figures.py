"""MAE learned-null search vs the joint box fit: calibration, injection-recovery, candidates.

Usage: python scripts/search_figures.py <search_dir> <hm_dir> <outdir> <field>...
Reads <search_dir>/heldout_{windows.parquet,stars.csv}, <search_dir>/<field>_inj_{stars.csv,truth.csv,joint.csv}
and <hm_dir>/<field>_joint_null.csv (from mae_search search/inject and joint).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "figure.dpi": 150})
QS = {"95%": 0.95, "99%": 0.99, "max": 1.0}
N_DENSE = 10            # injections with fewer good detections in the window before injection are unobservable


def bare(s):
    return s.split(":", 1)[1] if ":" in str(s) else str(s)


def load(sdir, hdir, fields):
    real = pd.read_csv(f"{sdir}/heldout_stars.csv")
    real["sid"] = real.star.map(bare)
    rows = []
    for k, f in enumerate(fields):
        jn = pd.read_csv(f"{hdir}/{f}_joint_null.csv")
        jn["sid"] = jn.star.astype(str)
        rm = real[real.sid.isin(jn.sid)]
        thr = {m: {q: float(np.quantile(v, p)) for q, p in QS.items()}
               for m, v in (("mae", rm.S_max.values), ("joint", jn.Lambda_joint.values))}
        tr = pd.read_csv(f"{sdir}/{f}_inj_truth.csv")
        tr["sid"] = tr.star.astype(str)
        mi = pd.read_csv(f"{sdir}/{f}_inj_stars.csv")
        mi["sid"] = mi.star.map(bare)
        ji = pd.read_csv(f"{sdir}/{f}_inj_joint.csv")
        ji["sid"] = ji.star.astype(str)
        r = tr.merge(mi[["sid", "S_max", "t0", "t1", "D", "L"]].rename(columns={"t0": "w0", "t1": "w1", "D": "D_mae"}),
                     on="sid").merge(ji[["sid", "Lambda_joint", "t0", "t1", "D"]].rename(
                         columns={"t0": "j0", "t1": "j1", "D": "D_joint"}), on="sid")
        for m, col in (("mae", "S_max"), ("joint", "Lambda_joint")):
            for q in QS:
                r[f"det_{m}_{q}"] = r[col] > thr[m][q]
        ov = lambda a, b: (np.minimum(r[b], r.t1_true) - np.maximum(r[a], r.t0_true)) > 0
        r["loc_mae"], r["loc_joint"] = ov("w0", "w1"), ov("j0", "j1")
        r["field"] = f
        rows.append(r)
        print(f"{f}: thresholds MAE S_max {thr['mae']}, joint Lambda {thr['joint']}")
    return real, pd.concat(rows, ignore_index=True)


def summary(inj):
    print(f"\n{len(inj)} injections (depth 0.1-1.5 mag, duration 0.5-20 yr, log-uniform)")
    for q in QS:
        a, b = inj[f"det_mae_{q}"], inj[f"det_joint_{q}"]
        print(f"  threshold {q:>4}: MAE {a.mean():.0%}  joint {b.mean():.0%}  "
              f"(MAE only {np.sum(a & ~b)}, joint only {np.sum(b & ~a)})")
    print(f"  localised (best window overlaps truth | detected at 99%): MAE {inj.loc[inj['det_mae_99%'], 'loc_mae'].mean():.0%}"
          f"  joint {inj.loc[inj['det_joint_99%'], 'loc_joint'].mean():.0%}")
    d = inj.n_good_in >= N_DENSE
    for lab, sub in ((f">= {N_DENSE} detections in window", inj[d]), (f"< {N_DENSE} (unobservable)", inj[~d])):
        print(f"  {lab}: n={len(sub)}  MAE {sub['det_mae_99%'].mean():.0%}  joint {sub['det_joint_99%'].mean():.0%}")
    inj = inj[d].copy()
    inj["Dbin"] = pd.cut(inj.D_true, [0.1, 0.2, 0.4, 0.8, 1.5])
    inj["Tbin"] = pd.cut(inj.T_true, [0.5, 2, 5, 10, 20])
    for b in ("Dbin", "Tbin"):
        print(inj.groupby(b, observed=True)[["det_mae_99%", "det_joint_99%"]].mean().round(2)
              .assign(n=inj.groupby(b, observed=True).size()).to_string())


def figure(W, real, inj, out):
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    ax = axs[0]
    for L, c in ((1, CONTEXT), (8, ORANGE), (40, BLUE)):
        t = np.sort(2 * W.S[W.L == L].values)[::-1]
        ax.plot(t, (np.arange(len(t)) + 1) / len(t), color=c, lw=1.6, label=f"L = {L / 2:g} yr windows")
    x = np.linspace(0, 40, 400)
    ax.plot(x, chi2.sf(x, 1), color=INK, lw=1, ls="--", label="chi2_1")
    ax.set_yscale("log")
    ax.set_xlim(0, 40)
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("2 S_W")
    ax.set_ylabel("fraction of windows above")
    ax.set_title("Calibration of the learned null (held-out fields)")
    ax.legend(fontsize=8)

    dense = inj[inj.n_good_in >= N_DENSE]
    for ax, var, bins, lab in ((axs[1], "D_true", [0.1, 0.15, 0.25, 0.4, 0.7, 1.5], "injected depth [mag]"),
                               (axs[2], "T_true", [0.5, 1.2, 3, 7, 20], "injected duration [yr]")):
        g = dense.groupby(pd.cut(dense[var], bins), observed=False)
        xm = np.sqrt(np.array(bins[:-1]) * np.array(bins[1:]))
        for m, c, name in (("joint", ORANGE, "joint box fit (Lambda)"), ("mae", BLUE, "MAE learned null (S_max)")):
            ax.plot(xm, g[f"det_{m}_99%"].mean(), "o-", color=c, ms=4, lw=1.6, label=name)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(lab)
        ax.set_ylabel("completeness at the field's 99% threshold")
        for xi, ni in zip(xm, g.size()):
            ax.annotate(f"n={ni}", (xi, 0.0), ha="center", va="bottom", fontsize=7, color=INK2)
        ax.legend(fontsize=8, loc="center right")
    axs[1].set_title(f"Injection-recovery vs depth ({len(dense)} injections\nwith >= {N_DENSE} detections in the window)")
    axs[2].set_title(f"Injection-recovery vs duration (same {len(dense)})")
    fig.savefig(f"{out}/fig_search.png")
    print("written", f"{out}/fig_search.png")


def main(sdir, hdir, out, *fields):
    W = pd.read_parquet(f"{sdir}/heldout_windows.parquet")
    print("calibration, all held-out windows:",
          {f"P(2S>{q:.2f})": round(float(np.mean(2 * W.S > q)), 4) for q in chi2.isf([0.05, 0.01, 0.001], 1)})
    print("by L:", W.assign(x=2 * W.S > chi2.isf(0.01, 1)).groupby("L").x.mean().round(4).to_dict())
    real, inj = load(sdir, hdir, fields)
    summary(inj)
    inj.to_csv(f"{sdir}/injection_recovery.csv", index=False)
    figure(W, real, inj, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
