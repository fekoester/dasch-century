"""Median-stack DASCH cutouts inside vs outside a time window and show the difference.

All cutouts share one TAN projection centred on the target, so they are pixel-aligned. Each plate is
background-subtracted and scaled so the mean aperture sum of the given comparison stars is 1; the
in-window and out-of-window medians are then differenced. A real change of the target leaves a
residual only at the target; a plate/calibration effect would leave residuals at every star.

Usage: python scripts/cutout_stack.py PHOT.csv ATLAS.json CUTDIR OUT.png SERIES T0 T1 B0 B1 [--zoom 60]
"""
import argparse, json, math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from cutout_phot import aper, R_AP


def main():
    ap = argparse.ArgumentParser()
    for k in ["phot", "atlas", "cutdir", "out", "series"]:
        ap.add_argument(k)
    for k in ["t0", "t1", "b0", "b1"]:
        ap.add_argument(k, type=float)
    ap.add_argument("--zoom", type=int, default=60)
    a = ap.parse_args()
    ph = pd.read_csv(a.phot)
    ph = ph[ph.series == a.series]
    stars = json.load(open(a.atlas))
    comp = [o for o in stars if 12.3 < o["m"] < 14.0 and 40 < math.hypot(o["x"], o["y"]) < 500]
    stacks = {}
    for name, (lo, hi) in {"in": (a.t0, a.t1), "out": (a.b0, a.b1)}.items():
        ims = []
        for _, r in ph[(ph.yr > lo) & (ph.yr < hi)].iterrows():
            hd = fits.open(f"{a.cutdir}/{r.series}{int(r.plate):05d}_0.fits")[0]
            d = hd.data.astype(float)
            d -= np.median(d)
            w = WCS(hd.header)
            xy = w.all_world2pix([[o["ra"], o["dec"]] for o in comp], 0)
            f = np.array([aper(d + 0.0, x, y) for x, y in xy])   # aper subtracts its own local bg
            f = f[np.isfinite(f) & (f > 0)]
            if len(f) < 5:
                continue
            ims.append(d / np.median(f))
        stacks[name] = (np.median(ims, axis=0), len(ims))
        print(name, len(ims))
    n = stacks["in"][0].shape[0]
    c = n // 2
    z = a.zoom
    sl = (slice(c - z, c + z + 1), slice(c - z, c + z + 1))
    dif = stacks["in"][0] - stacks["out"][0]
    # aperture-level numbers: target and comparison stars, in vs out
    w = WCS(fits.open(f"{a.cutdir}/{ph.iloc[0].series}{int(ph.iloc[0].plate):05d}_0.fits")[0].header)
    def ratio(x, y):
        fi, fo = aper(stacks["in"][0], x, y), aper(stacks["out"][0], x, y)
        return -2.5 * np.log10(fi / fo) if fi > 0 and fo > 0 else np.nan
    tx, ty = w.all_world2pix([[stars[0]["ra"] * 0 + float(w.wcs.crval[0]), float(w.wcs.crval[1])]], 0)[0]
    t_dm = ratio(tx, ty)
    xy = w.all_world2pix([[o["ra"], o["dec"]] for o in comp], 0)
    c_dm = np.array([ratio(x, y) for x, y in xy])
    print(f"target dm(in-out) = {t_dm:+.3f} (aperture-sum units); comps median {np.nanmedian(c_dm):+.3f} "
          f"sd {np.nanstd(c_dm):.3f} n={np.isfinite(c_dm).sum()}")
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    vmax = np.percentile(stacks["out"][0][sl], 99.7)
    for i, (k, t) in enumerate([("out", f"{a.series}: {a.b0:.0f}–{a.b1:.0f} (n={stacks['out'][1]})"),
                                ("in", f"{a.series}: {a.t0:.1f}–{a.t1:.1f} (n={stacks['in'][1]})")]):
        ax[i].imshow(stacks[k][0][sl], origin="lower", cmap="gray_r", vmin=0, vmax=vmax)
        ax[i].set_title(t, fontsize=10)
    dl = np.percentile(np.abs(dif[sl]), 99.5)
    ax[2].imshow(dif[sl], origin="lower", cmap="RdBu_r", vmin=-dl, vmax=dl)
    ax[2].set_title(f"in − out   (target Δm = {t_dm:+.2f}, comps {np.nanmedian(c_dm):+.2f}±{np.nanstd(c_dm):.2f})",
                    fontsize=10)
    for x in ax:
        x.add_patch(plt.Circle((z, z), R_AP, fill=False, color="C1", lw=1))
        x.set_xticks([]); x.set_yticks([])
    fig.text(0.5, 0.01, f"{2*z+1} px = {(2*z+1)*1.44/60:.1f}′ ; N up, E left; orange circle = target aperture",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()
