"""Independent aperture photometry of one star on DASCH plate cutouts.

Downloads 20' cutouts (/dasch/dr7/cutout, 1.44"/px, star = bright) for chosen plates, measures
background-subtracted aperture sums for the target and isolated ATLAS-refcat2 comparison stars,
fits a per-plate smooth calibration  m_cat = c0 + c1*s + c2*s^2  (s = -2.5 log10 sum) on the
comparisons, and reports the target residual  dm = m_cal(target) - <m_cal(target)>  per plate.
Comparison-star residuals are kept as a control.

Usage: python scripts/cutout_phot.py LC.json.gz ATLAS.json OUTDIR RA DEC  [--series rh ac i] [--comp 11.5 15]
(ATLAS.json is created by a querycat cone if missing.)
"""
import argparse, gzip, io, json, math, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from daschlab.apiclient import ApiClient
from daschlab.cutouts import _query_cutout

R_AP, R_IN, R_OUT = 10.0, 22.0, 32.0   # px (1.44"/px)


def atlas_cone(ra, dec, path, radius=540):
    """ATLAS-refcat2 stars around (ra, dec) via DASCH querycat, with offsets x, y in arcsec."""
    cat = ApiClient().invoke("/dasch/dr7/querycat", {"refcat": "atlas", "ra_deg": ra, "dec_deg": dec,
                                                    "radius_arcsec": radius})
    h = cat[0].split(",")
    out = []
    for line in cat[1:]:
        r = dict(zip(h, line.split(",")))
        out.append(dict(ra=float(r["ra_deg"]), dec=float(r["dec_deg"]), m=float(r["stdmag"]),
                        x=(float(r["ra_deg"]) - ra) * math.cos(math.radians(dec)) * 3600,
                        y=(float(r["dec_deg"]) - dec) * 3600))
    json.dump(out, open(path, "w"))


def plates(lc_path, series):
    lc = json.load(gzip.open(lc_path))
    h = lc[0].split(",")
    df = pd.DataFrame([l.split(",") for l in lc[1:]], columns=h)
    for c in ["date_jd", "plate_number", "solution_number", "limiting_mag_local", "magcal_magdep"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["yr"] = 2000 + (df.date_jd - 2451545) / 365.25
    df = df[df.series.isin(series) & df.magcal_magdep.lt(50)]
    return df.drop_duplicates(["series", "plate_number"])


def fetch(client, row, center, outdir):
    fn = f"{outdir}/{row.series}{int(row.plate_number):05d}_{int(row.solution_number)}.fits"
    if not os.path.exists(fn):
        for a in range(3):
            try:
                b = _query_cutout(client, row.series, int(row.plate_number), int(row.solution_number), center)
                open(fn, "wb").write(b)
                break
            except Exception as e:  # noqa: BLE001
                print("cutout fail", fn, e, file=sys.stderr)
    return fn if os.path.exists(fn) else None


def aper(d, x, y):
    n = d.shape[0]
    x0, y0 = int(round(x)), int(round(y))
    if not (R_OUT < x0 < n - R_OUT and R_OUT < y0 < n - R_OUT):
        return np.nan
    sl = d[y0 - 4:y0 + 5, x0 - 4:x0 + 5]          # recentre on the peak (PM over a century ~ 2 px)
    dy, dx = np.unravel_index(np.argmax(sl), sl.shape)
    x0, y0 = x0 + dx - 4, y0 + dy - 4
    s = int(R_OUT) + 1
    cut = d[y0 - s:y0 + s + 1, x0 - s:x0 + s + 1]
    yy, xx = np.mgrid[-s:s + 1, -s:s + 1]
    rr = np.hypot(xx, yy)
    bg = np.median(cut[(rr >= R_IN) & (rr < R_OUT)])
    f = (cut[rr < R_AP] - bg).sum()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lc"); ap.add_argument("atlas"); ap.add_argument("outdir")
    ap.add_argument("ra", type=float); ap.add_argument("dec", type=float)
    ap.add_argument("--series", nargs="+", default=["rh", "ac", "i"])
    ap.add_argument("--years", type=float, nargs=2, default=[1912, 1952])
    ap.add_argument("--comp", type=float, nargs=2, default=[11.5, 15.0], help="comparison-star mag range")
    ap.add_argument("--window", type=float, nargs=2, default=None,
                    help="t0 t1: print own vs DASCH shift in this window (pixel check of a candidate)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    center = SkyCoord(a.ra, a.dec, unit="deg")
    if not os.path.exists(a.atlas):
        atlas_cone(a.ra, a.dec, a.atlas)
    stars = json.load(open(a.atlas))
    # comparisons: 11.5 < m < 15, > 40" from target, no star brighter than m+3 within 40"
    comp = []
    for o in stars:
        r = math.hypot(o["x"], o["y"])
        if not (a.comp[0] < o["m"] < a.comp[1]) or r < 40 or r > 520:
            continue
        if all(p is o or math.hypot(o["x"] - p["x"], o["y"] - p["y"]) > 40 or p["m"] > o["m"] + 3 for p in stars):
            comp.append(o)
    print(len(comp), "comparison stars", file=sys.stderr)
    pl = plates(a.lc, a.series)
    pl = pl[(pl.yr > a.years[0]) & (pl.yr < a.years[1])]
    print(len(pl), "plates", file=sys.stderr)
    client = ApiClient()
    with ThreadPoolExecutor(4) as ex:
        fns = list(ex.map(lambda r: fetch(client, r, center, a.outdir), [r for _, r in pl.iterrows()]))
    rows = []
    for (_, r), fn in zip(pl.iterrows(), fns):
        if fn is None:
            continue
        hd = fits.open(fn)[0]
        d = hd.data.astype(float)
        w = WCS(hd.header)
        tx, ty = w.all_world2pix([[a.ra, a.dec]], 0)[0]
        ft = aper(d, tx, ty)
        cx = w.all_world2pix([[o["ra"], o["dec"]] for o in comp], 0)
        fc = np.array([aper(d, x, y) for x, y in cx])
        mc = np.array([o["m"] for o in comp])
        ok = np.isfinite(fc) & (fc > 0)
        if ok.sum() < 10 or not ft > 0:
            continue
        s = -2.5 * np.log10(fc[ok]); m = mc[ok]
        keep = np.ones(len(s), bool)
        for _ in range(3):                                # clipped quadratic fit
            p = np.polyfit(s[keep], m[keep], 2)
            res = m - np.polyval(p, s)
            sd = 1.4826 * np.median(np.abs(res[keep]))
            keep = np.abs(res) < 3 * max(sd, 0.05)
        st = -2.5 * np.log10(ft)
        rec = dict(series=r.series, plate=int(r.plate_number), yr=r.yr, lim=r.limiting_mag_local,
                   dasch_mag=r.magcal_magdep, m_cal=np.polyval(p, st), fit_sd=sd, n_comp=int(keep.sum()))
        for o, mm, f in zip(np.array(comp)[ok], m, s):
            rec[f"c{o['m']:.2f}_{o['ra']:.4f}"] = np.polyval(p, f) - mm
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(f"{a.outdir}/phot.csv", index=False)
    print(len(out), "plates measured", file=sys.stderr)
    if a.window:
        print(summarize(out, *a.window).round(3).to_string())


def summarize(d, t0, t1, max_fit_sd=0.35):
    """Pixel check: per series, median(in [t0, t1)) - median(within max(T, 8) yr outside) for the own
    photometry (m_cal), the DASCH magnitude on the same plates, and the comparison stars (median / sd / max).
    A real change shows up in both; a pipeline artefact (e.g. a PSF-dependent blend) only in DASCH."""
    d = d[d.fit_sd < max_fit_sd]
    pad = max(t1 - t0, 8.0)
    cc = [c for c in d.columns if c.startswith("c") and c[1:2].isdigit()]
    rows = []
    for s, x in d.groupby("series"):
        xi = x[(x.yr >= t0) & (x.yr < t1)]
        xo = x[((x.yr >= t0 - pad) & (x.yr < t0)) | ((x.yr >= t1) & (x.yr < t1 + pad))]
        if len(xi) < 3 or len(xo) < 3:
            continue

        def sh(c):
            a, b = xi[c].dropna(), xo[c].dropna()
            return a.median() - b.median(), 1.2533 * np.hypot(a.std() / np.sqrt(len(a)), b.std() / np.sqrt(len(b)))
        t, te = sh("m_cal")
        p, pe = sh("dasch_mag")
        cs = np.array([sh(c)[0] for c in cc])
        rows.append(dict(series=s, n_in=len(xi), n_out=len(xo), own=t, own_se=te, dasch=p, dasch_se=pe,
                         comp_med=np.nanmedian(cs), comp_sd=np.nanstd(cs)))
    r = pd.DataFrame(rows)
    if len(r):
        tot = {"series": "ALL"}
        for k in ["own", "dasch"]:
            w = 1 / r[k + "_se"] ** 2
            tot[k], tot[k + "_se"] = (w * r[k]).sum() / w.sum(), w.sum() ** -0.5
        r = pd.concat([r, pd.DataFrame([tot])], ignore_index=True)
    return r


if __name__ == "__main__":
    main()
