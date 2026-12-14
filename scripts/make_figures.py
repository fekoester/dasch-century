"""Diagnostic figures for a fitted field.

Usage: python scripts/make_figures.py <table.parquet> <fit_prefix> <baseline_csv> <outdir> [star_substr]

Writes:
  fig1_lightcurve.png        raw vs calibrated light curve of one star, with censored rows
  fig2_plates.png            learned plate zero-points and dropout across the century
  fig3_selection.png         empirical vs modelled non-detection probability
  fig4_slope_calibration.png slope significance: baseline (no plate model) vs hierarchical model
  fig5_injection.png         injection-recovery (if <fit_prefix>_inj_seed0.csv exists)
  fig6_joint.png             depth recovery, grid scan vs joint fit, and the joint detection statistic
  fig7_errors.png            error calibration of the joint fit: depth pulls, durations, edge pulls
"""
import os
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from jax.scipy.stats import norm as jnorm  # noqa: E402
from scipy.stats import norm  # noqa: E402

from dasch_century import hiermodel as hm  # noqa: E402

# reference palette (light mode), slots 1-3 only (scatter forms cap at three hues)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
MENZEL = (1953.0, 1968.0)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "axes.edgecolor": CONTEXT, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "text.color": INK,
})


def menzel(ax, label=False):
    ax.axvspan(*MENZEL, color="#f2f2f2", zorder=0, lw=0)
    if label:
        ax.text(np.mean(MENZEL), 0.98, "Menzel gap", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=INK2)


def load(table, prefix):
    df = hm.select_rows(pd.read_parquet(table))
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    return df, d, meta, p


def fig1_lightcurve(df, d, meta, p, star_substr, out, window=None, fname="fig1_lightcurve.png",
                    xjoint=None):
    j = int(np.flatnonzero([star_substr in s for s in meta["stars"]])[0])
    rows = np.flatnonzero(np.asarray(d["si"]) == j)
    mu, _ = hm.mu_sigma(p, d)
    mu = np.asarray(mu)[rows]
    a, b = (np.asarray(x)[j] for x in hm.constrained(p, d))
    tau = np.asarray(d["tau"])[rows]
    yr = df.year.values[rows]
    good, ctl = np.asarray(d["good"])[rows], np.asarray(d["ctl"])[rows]
    m, lim = np.asarray(d["m"])[rows], np.asarray(d["lim"])[rows]
    syst = mu - (a + b * tau)                  # plate + star x series terms
    evt_curve = None
    if xjoint is not None:                     # use the joint event + null solution for this star
        S = meta["S"]
        x = xjoint[j]
        dss_old = mu - a - b * tau             # = plate terms + delta_old
        ser = np.asarray(d["ps"])[np.asarray(d["pi"])][rows]
        pair_rows = np.asarray(d["xi"])[rows]
        delta_old = np.asarray(p["dss"])[pair_rows]
        plate_terms = dss_old - delta_old
        syst = plate_terms + x[4:4 + S][ser]
        a, b = x[0], x[1]
        evt_curve = (x[4 + S], x[5 + S], x[6 + S])          # D and the MAP edges (hard box)
    informative_nd = (~good) & (~ctl) & (lim > meta["refmag"][j] - 0.5)

    fig, axs = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, constrained_layout=True)
    ax = axs[0]
    menzel(ax, label=True)
    ax.scatter(yr[informative_nd], lim[informative_nd], marker="v", s=9, color=CONTEXT, lw=0,
               label="non-detection (plate limit)")
    ax.scatter(yr[ctl], lim[ctl] - 0.5, marker="v", s=9, color=ORANGE, lw=0, alpha=0.6,
               label="near-limit detection (censored)")
    ax.scatter(yr[good], m[good], s=6, color=INK2, lw=0, alpha=0.55, label="good detection")
    ax.set_ylabel("B magnitude (DASCH calibration)")
    ax.set_title(f"Raw DASCH light curve: {meta['stars'][j]}  (B = {meta['refmag'][j]:.2f})")
    lo = np.nanpercentile(m[good], 0.5) - 0.4
    ax.set_ylim(np.nanpercentile(m[good], 99.5) + 0.6, lo)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, markerscale=1.8)

    ax = axs[1]
    menzel(ax)
    corr = m[good] - syst[good]
    ax.scatter(yr[good], corr, s=6, color=BLUE, lw=0, alpha=0.55)
    # yearly medians
    yb = np.floor(yr[good])
    med = pd.Series(corr).groupby(yb).median()
    cnt = pd.Series(corr).groupby(yb).size()
    med = med[cnt >= 5]
    ax.plot(med.index + 0.5, med.values, "o", ms=3.2, color=INK, label="yearly median")
    tt = np.linspace(1885, 1990, 2000)
    if evt_curve is None:
        ax.plot(tt, a + b * (tt - hm.T0) / 100, color=ORANGE, lw=2,
                label=f"secular trend b = {b:+.3f} mag/century")
    else:
        D, e0, e1 = evt_curve
        box = ((tt >= e0) & (tt < e1)).astype(float)
        ax.plot(tt, a + b * (tt - hm.T0) / 100 + D * box, color=ORANGE, lw=2,
                label=f"joint fit: trend {b:+.3f} mag/cy + box event")
    ax.set_ylim(np.nanpercentile(corr, 99.5) + 0.15, np.nanpercentile(corr, 0.5) - 0.15)
    if window is not None:
        t0, T, D, how = window[:4]
        for a_ in axs:
            a_.axvspan(t0, t0 + T, color=ORANGE, alpha=0.12, lw=0, zorder=0)
        if len(window) > 4:                       # joint fit: D +- eD, edges +- posterior sd
            eD, et0, et1 = window[4:]
            for a_ in axs:
                for e, s_ in [(t0, et0), (t0 + T, et1)]:
                    a_.axvspan(e - s_, e + s_, color=ORANGE, alpha=0.22, lw=0, zorder=0)
            txt = (f"detected event ({how}): {t0:.1f} ± {et0:.1f} – {t0 + T:.1f} ± {et1:.1f}, "
                   f"ΔB = {D:+.2f} ± {eD:.2f} mag")
        else:
            txt = f"detected event ({how}): {t0:.1f}–{t0 + T:.1f}, ΔB = {D:+.2f} mag"
        ax.text(t0 + T / 2, 0.02, txt, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.5, color=INK)
    ax.set_ylabel("B, plate + series systematics removed")
    ax.set_title("After the hierarchical model: m − (z_p + k_p r + c_p χ + δ_i,series)"
                 + ("   [star terms from the joint event fit]" if evt_curve is not None else ""))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_xlim(1885, 1992)
    ax.set_xlabel("year")
    fig.savefig(f"{out}/{fname}")
    plt.close(fig)


def fig2_plates(prefix, out):
    pl = pd.read_csv(f"{prefix}_plates.csv")
    pl = pl[pl.n_good >= 10]
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for ax, col, lab, title in [
        (axs[0], "z", "zero-point z_p [mag]", "Plate zero-point offsets (relative to the field ensemble)"),
        (axs[1], "v", "excess scatter v_p [mag]", "Plate excess scatter (emulsion quality, focus, defects)"),
        (axs[2], "dropout", "dropout probability π_p", "Plate dropout: stars missing although the plate is deep enough"),
    ]:
        menzel(ax, label=(ax is axs[0]))
        ax.scatter(pl.year, pl[col], s=4, color=BLUE, lw=0, alpha=0.45)
        yb = (pl.year // 5) * 5 + 2.5
        med = pl.groupby(yb)[col].median()
        ax.plot(med.index, med.values, color=INK, lw=1.6, label="5-yr median")
        ax.set_ylabel(lab)
        ax.set_title(title)
    axs[0].set_ylim(-0.6, 0.6)
    axs[1].set_yscale("log")
    axs[2].set_yscale("log")
    axs[0].legend(loc="lower right", fontsize=8)
    axs[2].set_xlabel("year")
    axs[2].set_xlim(1885, 1992)
    fig.savefig(f"{out}/fig2_plates.png")
    plt.close(fig)


def fig3_selection(df, d, meta, p, out):
    mu, var0 = hm.mu_sigma(p, d)
    eta = hm.dropout_logits(p, d)
    lim = d["lim"]
    lam = lim + p["Delta"]
    sig_cw = jnp.sqrt(hm.E_CENS ** 2 + var0 + jnp.exp(2 * p["log_w"]))
    eps = jax.nn.sigmoid(p["epsc_logit"])
    pi = jax.nn.sigmoid(eta)
    p_nd = pi + (1 - pi) * (1 - eps) * jnorm.cdf((mu - lam) / sig_cw)
    good, ctl = np.asarray(d["good"]), np.asarray(d["ctl"])
    nd = (~good) & (~ctl)
    depth = np.asarray(lim - mu)                        # how far the plate reaches below the star
    bins = np.arange(-1.5, 3.01, 0.1)
    idx = np.digitize(depth, bins)
    emp = pd.Series(nd).groupby(idx).mean()
    mod = pd.Series(np.asarray(p_nd)).groupby(idx).mean()
    n = pd.Series(nd).groupby(idx).size()
    keep = (emp.index > 0) & (emp.index < len(bins)) & (n.values > 200)
    x = bins[emp.index[keep] - 1] + 0.05
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    ax.plot(x, emp.values[keep], "o", ms=4.5, color=INK, label="observed fraction of non-detections")
    ax.plot(x, mod.values[keep], color=ORANGE, lw=2, label="model: π + (1−π)(1−ε) Φ((μ−λ)/σ)")
    ax.set_yscale("log")
    ax.set_xlabel("plate limit − model magnitude of the star  [mag]   (positive = plate deep enough)")
    ax.set_ylabel("P(non-detection)")
    ax.set_title(f"Selection model check  (Δ = {float(p['Delta']):+.3f} mag, w = {float(jnp.exp(p['log_w'])):.2f} mag, "
                 f"ε = {float(eps):.3f})")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(f"{out}/fig3_selection.png")
    plt.close(fig)


def fig4_calibration(prefix, baseline_csv, out):
    if not os.path.exists(baseline_csv):
        return False
    st = pd.read_csv(f"{prefix}_stars.csv")
    bl = pd.read_csv(baseline_csv)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, constrained_layout=True)
    bins = np.linspace(-20, 20, 61)
    xx = np.linspace(-20, 20, 400)
    for ax, z, title, col in [
        (axs[0], bl.z_ser.clip(-19.9, 19.9), "Baseline: robust slope + series offsets\n(no plate model)", CONTEXT),
        (axs[1], st.zb.clip(-19.9, 19.9), "Hierarchical model\n(plates + star×series, marginalised)", BLUE),
    ]:
        ax.hist(z, bins=bins, density=True, color=col, edgecolor="white", linewidth=0.6)
        ax.plot(xx, norm.pdf(xx), color=ORANGE, lw=2)
        rsd = 1.4826 * np.median(np.abs(z - np.median(z)))
        ax.set_title(title)
        ax.text(0.98, 0.95, f"n = {len(z)}\nrobust sd = {rsd:.2f}\n|z| > 3: {np.mean(np.abs(z) > 3):.0%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_xlabel("slope significance  z = b / σ_b   (clipped at ±20)")
    axs[0].set_ylabel("density")
    axs[1].text(2.2, 0.36, "N(0,1)", color=INK2, fontsize=8.5)
    fig.savefig(f"{out}/fig4_slope_calibration.png")
    plt.close(fig)


def fig5_injection(prefix, out):
    fn = f"{prefix}_inj_seed0.csv"
    nul = f"{prefix}_scan_null.csv"
    if not (os.path.exists(fn) and os.path.exists(nul)):
        return False
    rec = pd.read_csv(fn)
    null = pd.read_csv(nul)
    clean = null[~null.star.isin(rec.star)]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8), constrained_layout=True)
    ax = axs[0]
    bins = np.logspace(-0.5, np.log10(max(rec.Lambda.max(), clean.Lambda.max()) * 1.2), 35)
    ax.hist(clean.Lambda, bins=bins, color=CONTEXT, edgecolor="white", lw=0.6, label="field stars (no injection)")
    ax.hist(rec.Lambda, bins=bins, color=BLUE, edgecolor="white", lw=0.6, alpha=0.85, label="injected dimmings")
    if "Lambda_detonly" in rec:
        ax.hist(rec.Lambda_detonly.clip(lower=0.35), bins=bins, histtype="step", color=ORANGE, lw=1.6,
                label="injected, detections only")
    top = ax.get_ylim()[1] * 1.7
    ax.set_ylim(0, top)
    ax.axvline(clean.Lambda.max(), color=INK, lw=1, ls="--")
    ax.text(clean.Lambda.max() * 1.1, top * 0.62, "max of\nfield stars", fontsize=8, color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("event statistic Λ (log-likelihood gain)")
    ax.set_ylabel("stars")
    ax.set_title("Detection statistic")
    ax.legend(fontsize=7.5, loc="upper left", ncol=1)
    ax = axs[1]
    ax.plot([0.9, 2.6], [0.9, 2.6], color=CONTEXT, lw=1)
    ax.scatter(rec.D_true, rec.D, s=22, color=BLUE, edgecolor="white", lw=0.8)
    ax.set_xlabel("injected depth [mag]")
    ax.set_ylabel("recovered depth (grid) [mag]")
    ax.set_title("Depth (points below the line: partly absorbed by δ_i,series)", fontsize=9)
    ax = axs[2]
    ax.plot([1890, 1980], [1890, 1980], color=CONTEXT, lw=1)
    ax.scatter(rec.t0_true, rec.t0, s=22, color=BLUE, edgecolor="white", lw=0.8)
    menzel(ax)
    ax.set_xlabel("injected start year")
    ax.set_ylabel("recovered start year")
    ax.set_title("Timing")
    fig.savefig(f"{out}/fig5_injection.png")
    plt.close(fig)
    return True


def fig6_joint(prefix, out):
    """Depth recovery: grid scan on top of the null fit vs joint event + null fit."""
    fj, fs = f"{prefix}_joint_inj_seed0.csv", f"{prefix}_inj_seed0.csv"
    if not (os.path.exists(fj) and os.path.exists(fs)):
        return False
    rj, rs = pd.read_csv(fj), pd.read_csv(fs)
    jn = pd.read_csv(f"{prefix}_joint_null.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8), constrained_layout=True)
    for ax, r, col, title in [(axs[0], rs, CONTEXT, "Grid scan on the null fit"),
                              (axs[1], rj, BLUE, "Joint event + null fit")]:
        ax.plot([0.9, 2.6], [0.9, 2.6], color=INK2, lw=1)
        ax.scatter(r.D_true, r.D, s=20, color=col, edgecolor="white", lw=0.7)
        dD = r.D - r.D_true
        ax.text(0.03, 0.97, f"median bias {np.median(dD):+.2f} mag\nrobust sd {1.4826 * np.median(np.abs(dD - np.median(dD))):.2f} mag",
                transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_xlabel("injected depth [mag]")
        ax.set_title(title)
        ax.set_ylim(-0.3, 3.1)
    axs[0].set_ylabel("recovered depth [mag]")
    ax = axs[2]
    clean = jn[~jn.star.isin(rj.star)]
    bins = np.logspace(-1, np.log10(max(rj.Lambda_joint.max(), 10) * 1.3), 40)
    ax.hist(clean.Lambda_joint.clip(lower=0.11), bins=bins, color=CONTEXT, edgecolor="white", lw=0.6, label="field stars")
    ax.hist(rj.Lambda_joint.clip(lower=0.11), bins=bins, color=BLUE, edgecolor="white", lw=0.6, alpha=0.85, label="injected")
    top = ax.get_ylim()[1] * 1.5
    ax.set_ylim(0, top)
    ax.axvline(clean.Lambda_joint.max(), color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("profile log-likelihood ratio Λ_joint")
    ax.set_title("Joint-fit detection statistic")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(f"{out}/fig6_joint.png")
    plt.close(fig)
    return True


def fig7_errors(prefix, out):
    """Error calibration of the joint fit on injections: depth pulls and edge/duration recovery,
    before (v1: soft box, Laplace errors, coarse-grid edges) and after."""
    fj, fo = f"{prefix}_joint_inj_seed0.csv", f"{prefix}_joint_inj_seed0_v1.csv"
    if not (os.path.exists(fj) and os.path.exists(fo)):
        return False
    rn, ro = pd.read_csv(fj), pd.read_csv(fo)
    if "et0" not in rn:
        return False
    zz = np.linspace(-6, 6, 400)
    gauss = np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi)
    rsd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), constrained_layout=True)

    ax = axs[0]
    bins = np.linspace(-6, 6, 31)
    zo, zn = ((ro.D - ro.D_true) / ro.eD).clip(-5.9, 5.9), ((rn.D - rn.D_true) / rn.eD).clip(-5.9, 5.9)
    ax.hist(zo, bins=bins, density=True, color=CONTEXT, edgecolor="white", lw=0.6,
            label=f"v1: Laplace (GN) error   robust sd {rsd(zo):.2f}")
    ax.hist(zn, bins=bins, density=True, color=BLUE, edgecolor="white", lw=0.6, alpha=0.85,
            label=f"v2: sandwich + drift + edges   robust sd {rsd(zn):.2f}")
    ax.plot(zz, gauss, color=INK, lw=1.4, label="N(0, 1)")
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("depth pull (D − D_true) / σ_D")
    ax.set_title("Depth errors")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axs[1]
    lim = [10, 22]
    ax.plot(lim, lim, color=INK2, lw=1)
    ax.scatter(ro.T_true, ro["T"], s=14, color=CONTEXT, lw=0, label=f"v1   median ΔT {np.median(ro['T'] - ro.T_true):+.2f} yr")
    ax.errorbar(rn.T_true, rn["T"], yerr=rn.eT, fmt="o", ms=4, color=BLUE, mec="white", mew=0.6, elinewidth=0.8,
                capsize=0, label=f"v2 ± posterior sd   median ΔT {np.median(rn['T'] - rn.T_true):+.2f} yr")
    ax.set_xlim(*lim)
    ax.set_ylim(4, 28)
    ax.set_xlabel("injected duration T [yr]")
    ax.set_ylabel("recovered duration [yr]")
    ax.set_title("Durations")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axs[2]
    z0 = ((rn.t0 - rn.t0_true) / rn.et0).clip(-5.9, 5.9)
    z1 = ((rn.t1 - rn.t1_true) / rn.et1).clip(-5.9, 5.9)
    ax.hist([z0, z1], bins=bins, density=True, color=[BLUE, AQUA], edgecolor="white", lw=0.6,
            label=[f"start edge   robust sd {rsd(z0):.2f}", f"end edge   robust sd {rsd(z1):.2f}"])
    ax.plot(zz, gauss, color=INK, lw=1.4, label="N(0, 1)")
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("edge pull (e − e_true) / σ_e")
    ax.set_title("Edge errors (v2, exact inter-night posterior)")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(f"{out}/fig7_errors.png")
    plt.close(fig)
    return True


def main(table, prefix, baseline_csv, out, star_substr="420061551442725"):
    os.makedirs(out, exist_ok=True)
    df, d, meta, p = load(table, prefix)
    window = None
    if os.path.exists(f"{prefix}_joint_null.csv"):
        jn = pd.read_csv(f"{prefix}_joint_null.csv")
        hit = jn[jn.star.str.contains(star_substr)]
        if len(hit) and hit.Lambda_joint.iloc[0] > 50:
            h = hit.iloc[0]
            window = (h.t0, h["T"], h.D, "joint fit") + ((h.eD, h.et0, h.et1) if "et0" in hit else ())
    if window is None and os.path.exists(f"{prefix}_scan_null.csv"):
        sc = pd.read_csv(f"{prefix}_scan_null.csv")
        hit = sc[sc.star.str.contains(star_substr)]
        if len(hit) and hit.Lambda.iloc[0] > 50:
            window = tuple(hit[["t0", "T", "D"]].iloc[0]) + ("grid scan",)
    xj = None
    if os.path.exists(f"{prefix}_joint_null_x.npz") and window is not None and window[3] == "joint fit":
        xj = np.load(f"{prefix}_joint_null_x.npz", allow_pickle=True)["x_evt"]
    fig1_lightcurve(df, d, meta, p, star_substr, out, window=window, xjoint=xj)
    fig2_plates(prefix, out)
    fig3_selection(df, d, meta, p, out)
    fig4_calibration(prefix, baseline_csv, out)
    fig5_injection(prefix, out)
    fig6_joint(prefix, out)
    fig7_errors(prefix, out)
    print("figures written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
