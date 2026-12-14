"""Per-star gain of the MAE and the two GP baselines over the calibrated null (validation stars).

Usage: python scripts/mae_figures.py <out_prefix> <outdir>
Reads <out_prefix>_analysis.csv and _log.csv (from `python -m dasch_century.mae analyze/train`).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "figure.dpi": 150})


def main(prefix, out):
    ev = pd.read_csv(f"{prefix}_analysis.csv")
    log = pd.read_csv(f"{prefix}_log.csv")
    s = np.exp(ev.log_s)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)

    ax = axs[0]
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(log.step, log.val_gain_nats_per_row * 1e3, "o-", color=BLUE, ms=3.5, lw=1.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("val gain over null [millinats / plate]")
    ax.set_title("Masked-plate gain during training")

    ax = axs[1]
    ax.axhline(0, color=INK2, lw=1)
    ax.scatter(s, ev.gain_gp * 1e3, s=14, color=CONTEXT, lw=0, label="GP-field (short drift kernel)")
    if "gain_gpml" in ev:
        ax.scatter(s, ev.gain_gpml * 1e3, s=16, color=ORANGE, edgecolor="white", lw=0.5,
                   label="GP-ML (per-star kernel)")
    ax.scatter(s, ev.gain_mae * 1e3, s=18, color=BLUE, edgecolor="white", lw=0.5, label="MAE")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("star excess scatter s_i [mag]")
    ax.set_ylabel("gain over null [millinats / plate]")
    ax.set_title("Per validation star")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.95)

    ax = axs[2]
    ms = [m for m in ("gp", "gpml", "mae") if f"lp_{m}" in ev]
    best_gp = ev[[f"gain_{m}" for m in ms if m != "mae"]].max(axis=1)
    d = (ev.gain_mae - best_gp) * 1e3
    q = pd.qcut(ev.log_s, 4, labels=["Q1\nquietest", "Q2", "Q3", "Q4\nmost variable"])
    tot = ev.groupby(q, observed=True).apply(
        lambda g: pd.Series({m: (g[f"lp_{m}"].sum() - g.lp_null.sum()) / g.n_masked.sum() * 1e3 for m in ms}))
    x = np.arange(len(tot))
    col = dict(gp=CONTEXT, gpml=ORANGE, mae=BLUE)
    lab = dict(gp="GP-field", gpml="GP-ML", mae="MAE")
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        ax.bar(x + (i - (len(ms) - 1) / 2) * w, tot[m], w * 0.92, color=col[m], label=lab[m])
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, tot.index)
    ax.set_xlabel("quartile of excess scatter s_i")
    ax.set_ylabel("pooled gain over null [millinats / plate]")
    ax.set_title(f"By variability (MAE > best GP on {np.mean(d > 0):.0%} of stars)")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(f"{out}/fig_mae_gain.png")
    print("written", f"{out}/fig_mae_gain.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
