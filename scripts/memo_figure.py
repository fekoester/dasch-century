"""Figure for memo_test.py: relative score change S_B/S_A - 1 vs window score, trained-on field vs control.

Usage: python scripts/memo_figure.py PAIRS.parquet OUT.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

m = pd.read_parquet(sys.argv[1])
edges = np.array([1, 2, 5, 10, 20, 50, 200])
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for st, col, lab in [("X", "#2a6fdb", "f005p60 (in the original model's training set)"),
                     ("C", "#7a7a7a", "control fields f330p30, f110p35 (held out of both)")]:
    x = m[(m.set == st) & (m.Sm >= 1)]
    b = pd.cut(x.Sm, edges, right=False)
    r = (x.S_b / x.S_a - 1)
    g = r.groupby(b, observed=True)
    med = g.median()
    lo, hi = g.quantile(0.25), g.quantile(0.75)
    n = g.size()
    xc = np.sqrt(edges[:-1] * edges[1:])[: len(med)]
    ax.fill_between(xc, lo * 100, hi * 100, color=col, alpha=0.15, lw=0)
    ax.plot(xc, med * 100, "o-", color=col, lw=2, ms=6)
    ax.text(xc[-1] * 1.15, med.iloc[-1] * 100, lab.split(" (")[0], color="#333333", fontsize=8, va="center")
ax.axhline(0, color="0.6", lw=0.8)
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.minorticks_off()
ax.set_xlim(1, 400)
ax.set_xlabel("window score S (max of the two models)")
ax.set_ylabel("S(held-out model) / S(trained model) − 1  [%]")
ax.set_title("Memorisation: retraining without f005p60 raises its scores, not the controls'\n"
             "median and interquartile range of span windows", fontsize=9)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150)
