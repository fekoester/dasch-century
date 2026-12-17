"""Figures for paper/ (PDF). Run from the scratch root (data/, out/ present).

usage: PYTHONPATH=scripts:src python scripts/paper_figures.py <repo> fields|lightcurves|completeness|limits|all
"""
import glob
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # categorical, fixed order
BANDS = ["0-5", "5-15", "15-40", "40-90"]
BAND_C = {"0-5": "#0e3d7e", "5-15": "#1b64be", "15-40": "#338ced", "40-90": "#84b9f3"}  # ordinal blue ramp
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def grid(ax):
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def fields(repo, out):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    A = pd.concat([pd.read_csv(f"out/{p}_fields.csv") for p in ("p1", "p2")])
    dev = pd.read_csv(f"{repo}/fields/mae_fields.csv")
    g = SkyCoord(ra=dev.ra.values * u.deg, dec=dev.dec.values * u.deg).galactic
    fig = plt.figure(figsize=(6.6, 3.4))
    ax = fig.add_subplot(111, projection="aitoff")
    ax.grid(color=GRID, lw=0.5)

    def lon(l):
        return -np.radians(((np.asarray(l) + 180) % 360) - 180)   # l increases to the left
    ax.scatter(lon(A.l), np.radians(A.b), s=9, c=CAT[0], edgecolors="white", linewidths=0.4,
               label=f"search fields ({len(A)})", zorder=3)
    ax.scatter(lon(g.l.deg), np.radians(g.b.deg), s=22, marker="D", c=CAT[1], edgecolors="white",
               linewidths=0.5, label=f"development fields ({len(dev)})", zorder=4)
    ax.set_xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]))
    ax.set_xticklabels(["150°", "120°", "90°", "60°", "30°", "0°", "330°", "300°", "270°", "240°", "210°"],
                       color=INK2, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(f"{out}/fig_fields.pdf")


def _lc(ax, table, prefix, sid, t0, t1, title, families=None, ylim=(1.2, -1.6), ref_series=None):
    # plate-calibrated magnitude with the star x series offsets removed (they can absorb part of an event or an
    # artefact), referenced to the star's median outside the window
    import jax.numpy as jnp
    from dasch_century import events as ev
    from dasch_century import hiermodel as hm
    df, d, meta, p = ev.load_fit(prefix, table)
    p = dict(p, dss=jnp.zeros_like(p["dss"]))
    mu = np.asarray(hm.mu_sigma(p, d)[0])
    df = df.assign(mu0=mu, r=df.m - mu)
    s = df[df.star == sid].copy()
    outside = (s.cens == 0) & ((s.year < t0) | (s.year >= t1))
    if ref_series:
        outside &= s.series.isin(ref_series)
    ref = s.r[outside].median()
    s["r"] -= ref
    s["mu0"] += ref
    good = s[s.cens == 0]
    nd = s[s.cens != 0]
    order = good.series.value_counts()
    if families:
        top = [x for x in families if x in order.index]
    else:
        top = list(order.index[:6])
    ax.axvspan(t0, t1, color="#f2f2f2", zorder=0, lw=0)
    ax.scatter(nd.year, (nd.L - nd.mu0).clip(upper=ylim[0] - 0.05), marker="v", s=3, c="#dcdcdc", lw=0,
               zorder=1, label="non-detection (fainter than)")
    oth = good[~good.series.isin(top)]
    ax.scatter(oth.year, oth.r, s=2, c="#c8c8c8", lw=0, zorder=2, label="other series")
    for k, ser in enumerate(top):
        g = good[good.series == ser]
        ax.scatter(g.year, g.r, s=4, c=CAT[k % len(CAT)], lw=0, zorder=3, label=f"{ser} ({len(g)})")
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_ylim(*ylim)
    ax.set_xlim(1885, 1991)
    ax.set_ylabel(r"$\Delta m$ [mag]")
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.legend(loc="lower left", ncol=4, fontsize=6.5, markerscale=2.2, handletextpad=0.2, columnspacing=0.8)
    grid(ax)


def lightcurves(repo, out):
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.0), sharex=True)
    _lc(axs[0], "data/field_yzcep.parquet", "out/hm/field_yzcep", "155573923_422180121571717", 1925.0, 1941.0,
        "(a) YZ Cep, positive control: every series that observed it in 1925\u201341 fades together",
        ylim=(2.2, -1.2))
    _lc(axs[1], "data/p1_f158p61.parquet", "out/hm/p1_f158p61", "158256148_410314351604951", 1965.0, 1981.0,
        "(b) artefact: Damon dnb/dny read the star 1 mag bright in 1968\u201380; the fine series rh does not",
        families=["dnb", "dny", "dnr", "rh", "ac", "i"], ylim=(1.0, -1.8), ref_series=["rh"])
    axs[1].set_xlabel("year")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(f"{out}/fig_lightcurves.pdf")


def completeness(repo, out):
    V = pd.concat([pd.read_csv(f) for f in glob.glob("out/inj_vet/*.csv")])
    I = pd.concat([pd.read_csv(f"{repo}/results/{p}/{p}_inj_injections.csv") for p in ("p1", "p2")])
    I = I[I.T_true >= 2]
    I["band"] = pd.cut(I.absb, [0, 5, 15, 40, 90], right=False, labels=BANDS)
    key = I.field + "|" + I.star.astype(str)
    v = V.assign(key=V.field + "|" + V.star.astype(str)).set_index("key").verdict
    I["survive"] = key.map(v).fillna("").str.startswith("multi-series consistent")
    I["survive"] &= I.det
    edges = np.array([0.1, 0.2, 0.35, 0.6, 1.0, 1.5])
    mid = np.sqrt(edges[1:] * edges[:-1])
    I["dep"] = pd.cut(I.D_true, edges)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, col, ttl in ((axs[0], "det", "(a) detection: $S_{\\max}>q_{99}$"),
                         (axs[1], "survive", "(b) detection and vetting")):
        for b in BANDS:
            g = I[I.band == b].groupby("dep", observed=False)[col].agg(["mean", "size"])
            se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"].clip(lower=1))
            ax.errorbar(mid, g["mean"], yerr=se, color=BAND_C[b], lw=1.6, marker="o", ms=3.5, capsize=0,
                        elinewidth=0.8, label=f"$|b|$ {b}°")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.35, 0.6, 1.0, 1.5])
        ax.set_xticklabels(["0.1", "0.2", "0.35", "0.6", "1.0", "1.5"])
        ax.set_xlabel("injected depth [mag]  (2–20 yr)")
        ax.set_title(ttl, loc="left", fontsize=8.5)
        ax.set_ylim(0, 1)
        grid(ax)
    axs[0].set_ylabel("completeness (all injections)")
    axs[1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_completeness.pdf")


def limits(repo, out):
    R = pd.read_csv(f"{repo}/results/limits.csv")
    edges = [0.1, 0.2, 0.35, 0.6, 1.0, 1.5]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    col = "f95_vet" if "f95_vet" in R else "f95"
    for k, (dur, off) in enumerate((("2-20 yr", 1.0), ("0.5-2 yr", 1.0))):
        r = R[R.dur == dur].reset_index(drop=True)
        xs, ys = [], []
        for i, f in enumerate(r[col]):
            xs += [edges[i], edges[i + 1]]
            ys += [f, f]
        ax.plot(xs, ys, color=CAT[k], lw=1.6, label=dur.replace("-", "–"), zorder=3)
        if col != "f95":
            ys0 = np.repeat(r["f95"].values, 2)
            ax.plot(xs, ys0, color=CAT[k], lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(edges)
    ax.set_xticklabels(["0.1", "0.2", "0.35", "0.6", "1.0", "1.5"])
    ax.set_xlabel("depth [mag]")
    ax.set_ylabel("95% upper limit on $f$")
    ax.legend(loc="upper right", fontsize=7, title="duration", title_fontsize=7)
    grid(ax)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_limits.pdf")


if __name__ == "__main__":
    repo, what = sys.argv[1], sys.argv[2]
    out = f"{repo}/paper/figures"
    os.makedirs(out, exist_ok=True)
    for name in (["fields", "lightcurves", "completeness", "limits"] if what == "all" else [what]):
        globals()[name](repo, out)
        print("wrote", name)
