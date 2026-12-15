"""Candidate list from learned-null searches: coherence veto, per-field significance, flags, light curves.

Usage: python scripts/candidates.py <params.pkl> <out_prefix> <figdir> --fields <name>... --npz <mae.npz>...
           --windows <windows.parquet>... [--joint <field>=<joint_null.csv>...] [--heldout <name>...] [--top 16]
<windows> are mae_search outputs; field indices inside them refer to the order of --npz / --fields.
Writes <out_prefix>_candidates.csv and <figdir>/fig_candidates.png.
"""
import argparse

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dasch_century import mae
from dasch_century import mae_search as ms

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 8, "figure.dpi": 150})


def clean_best(W, C, scale=None):
    W = W.rename(columns={"S_raw": "S_nog"})  # v4 windows carry S_raw = S before the grid-edge cap
    W = W.assign(vetoed=ms.apply_veto(W, C, scale=scale))
    keep = W[~W.vetoed]
    best = keep.loc[keep.groupby("star").S.idxmax()].rename(columns={"S": "S_clean"})
    raw = W.groupby("star").S.max().rename("S_raw")
    return best.merge(raw, left_on="star", right_index=True).reset_index(drop=True)


def light_curve(ax, params, data, i, row):
    """Good detections (dots), CTL (open triangles at the censoring level) and non-detections (ticks at the
    plate limit), all minus the star's null zero-point. Band: MAE prediction of the hidden window +- u;
    orange: the fitted shift D on top of it."""
    sl = slice(data.start[i], data.start[i] + data.n[i])
    r = {k: data.rows["r_" + k][sl] for k in ("year", "mu0", "m", "good", "ctl", "lim")}
    a = data.star["s_a"][i]
    good, ctl = r["good"].astype(bool), r["ctl"].astype(bool)
    nd = ~good & ~ctl
    res = r["m"] - r["mu0"]
    ax.plot(r["year"][nd], (r["lim"] - r["mu0"])[nd], "|", color=CONTEXT, ms=4, alpha=0.5, label="non-det. (limit)")
    ax.plot(r["year"][ctl], (r["lim"] - 0.5 - r["mu0"])[ctl], "v", mfc="none", mec=INK2, ms=3, mew=0.6,
            label="near-limit (censored)")
    ax.plot(r["year"][good], res[good], ".", color=INK, ms=2, alpha=0.6, label="detection")
    s = int(round((row.t0 - mae.T_LO) / mae.BIN))
    L = int(row.L)
    bt = {k: jnp.asarray(v) for k, v in data.batch([i]).items()}
    mk = np.zeros((1, mae.NB), bool)
    mk[0, s:s + L] = True
    o, u, _, _ = (np.asarray(x)[0] for x in mae.predict(params, bt, jnp.asarray(mk)))
    tb = mae.T_LO + mae.BIN * np.arange(s, s + L + 1)
    oo = np.r_[o[s:s + L], o[s + L - 1]]
    uu = np.r_[u[s:s + L], u[s + L - 1]]
    ax.fill_between(tb, oo - 2 * uu, oo + 2 * uu, step="post", color=BLUE, alpha=0.25, lw=0, label="MAE prediction")
    ax.step(tb, oo + row.D, where="post", color=ORANGE, lw=1.6, label="fitted shift")
    ax.axvspan(row.t0, row.t1, color=BLUE, alpha=0.06, lw=0)
    lo = np.nanpercentile(res[good], 0.5) if good.any() else -1
    hi = max(np.nanpercentile(res[good], 99.5) if good.any() else 1, row.D + 0.3)
    ax.set_ylim(max(hi + 0.4, 0.6), min(lo - 0.4, -0.6))
    ax.set_xlim(1885, 1990)
    ax.set_title(f"{row.star}  [{row.fname}]\nS={row.S_clean:.1f}  D={row.D:+.2f}  {row.t0:.1f}-{row.t1:.1f}"
                 + (f"  ({row.flag})" if isinstance(row.flag, str) and row.flag else ""), fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("out")
    ap.add_argument("figdir")
    ap.add_argument("--fields", nargs="+", required=True)
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--joint", nargs="*", default=[])
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--p-veto", type=float, default=1e-4)
    ap.add_argument("--veto-scale", type=float, default=None,
                    help="a vetoed window only vetoes windows >= 1/scale of its length (phase 1 uses 4)")
    o = ap.parse_args()
    jax.config.update("jax_enable_x64", False)

    W = pd.concat([pd.read_parquet(p) for p in o.windows], ignore_index=True)
    C = ms.coherence(W, p_veto=o.p_veto)
    V = C[C.veto_dim | C.veto_bri].assign(fname=lambda d: [o.fields[f] for f in d.field])
    print(f"{len(W)} windows, {W.star.nunique()} stars; vetoed (field-coherent) windows: {len(V)}")
    print(V[["fname", "L", "t0", "t1", "n", "n_dim", "n_bri"]].to_string(index=False))
    B = clean_best(W, C, o.veto_scale)
    B["fname"] = [o.fields[f] for f in B.field]
    B["heldout"] = B.fname.isin(o.heldout)
    data = mae.Data(o.npz)
    idx = {n: k for k, n in enumerate(data.names)}
    j = [idx[s] for s in B.star]
    B["refmag"], B["log_s"] = data.star["s_refmag"][j], data.star["s_log_s"][j]
    B["flag"] = ms.flags(B)
    thr = B.groupby("fname").S_clean.quantile(0.99).rename("field_q99")
    B = B.merge(thr, left_on="fname", right_index=True)
    B["excess"] = B.S_clean / B.field_q99
    B["sid"] = B.star.str.split(":", n=1).str[1]
    for spec in o.joint:
        f, path = spec.split("=")
        jn = pd.read_csv(path)
        jn["sid"] = jn.star.astype(str)
        m = B.fname == f
        B.loc[m, "Lambda_joint"] = B.loc[m, "sid"].map(jn.set_index("sid").Lambda_joint)
    B = B.sort_values("S_clean", ascending=False).reset_index(drop=True)
    B.to_csv(f"{o.out}_candidates.csv", index=False)
    cols = ["star", "fname", "heldout", "L", "t0", "t1", "n_good", "S_clean", "S_raw", "D", "sD", "log_s",
            "refmag", "flag", "excess"] + (["Lambda_joint"] if o.joint else [])
    print(B[cols].head(40).round(2).to_string())

    sel = B[(B.flag.fillna("") == "")].head(o.top)
    n = len(sel)
    if n == 0:
        print("no unflagged candidates; no figure")
        return
    nc = 4
    fig, axs = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(13, 2.6 * np.ceil(n / nc)), constrained_layout=True,
                            squeeze=False)
    params = mae.load_params(o.params)
    for ax, (_, row) in zip(axs.flat, sel.iterrows()):
        light_curve(ax, params, data, idx[row.star], row)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    axs.flat[0].legend(fontsize=6, loc="lower left")
    for ax in axs[:, 0]:
        ax.set_ylabel("m - null [mag]")
    fig.suptitle("Top unflagged candidates of the learned-null search (brighter up)", fontsize=10)
    fig.savefig(f"{o.figdir}/fig_candidates.png")
    print("written", f"{o.figdir}/fig_candidates.png")


if __name__ == "__main__":
    main()
