"""Plate-series consistency of candidate shifts: is the event seen simultaneously by independent telescopes?

For each candidate (star, window [t0, t1)) the residuals of good detections against the hierarchical null,
r = m - mu0, are split by plate series. Per series: shift = mean(r | in window) - mean(r | same series, within
max(T, 5) yr outside the window), with standard errors from the scatter. A real change of the star moves all
series together (chi2 of the shifts about their weighted mean is ~ dof; several series significant on their
own). A calibration, blending or series-specific artefact shows up in one series only.
Fadings carried by non-detections are tested by detfrac(): detection fraction on plates deep enough to see the
star, inside vs outside the window, per series. Local zero-point errors are tested by neighbours(): the same
shift for the nearest stars on the same plates, and for the differential light curve. Blends and
misidentifications (two levels alternating plate by plate) are tested by bimodal(). Field-wide systematics are
tested by peers(): the same shift statistic for every star of similar magnitude in the field. PSF-dependent
blends (neighbours merging into the target's isophote on plates with broad images) are tested by
blend_risk(): the flux of catalogued neighbours within 60"/120", and the trend of the per-series shifts
with the series' image size (a real change is the same on sharp and coarse plates).

Usage: python scripts/series_check.py <candidates.csv> <data_dir> <hm_dir> <out.csv> [--top 30]
(<data_dir>/<field>/lc_<sid>.json.gz is read for the per-series image size, if present.)
"""
import argparse
import gzip
import json
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import chi2

from dasch_century import hiermodel as hm


def residuals(table, prefix):
    df = hm.select_rows(pd.read_parquet(table))
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    mu0, _ = (np.asarray(x) for x in hm.mu_sigma(p, d))
    df = df.assign(mu0=mu0, r=df.m - mu0)
    return df


# Series that share cameras, site and epoch are one instrument family for the independence test: the Damon
# patrol cameras (1960s-1980s, blue/red/yellow) read whole fields bright together in some years (f158p61 in
# phase 1, four phase-2 brightenings), so dnb + dnr agreeing is one telescope, not two.
FAMILY = {"dnb": "damon_n", "dnr": "damon_n", "dny": "damon_n", "dsb": "damon_s", "dsr": "damon_s", "dsy": "damon_s"}


def families_2sig(R, mean):
    """Number of distinct instrument families among the series significant at 2 sigma with the sign of the mean."""
    if len(R) == 0:
        return 0
    sig = (R["shift"] / R.se > 2) if mean > 0 else (R["shift"] / R.se < -2)
    return int(R.series[sig].map(lambda x: FAMILY.get(x, x)).nunique())


def check(df, star, t0, t1, min_n=4):
    T = t1 - t0
    pad = max(T, 5.0)
    s = df[(df.star == star) & (df.cens == 0)]
    inn = s[(s.year >= t0) & (s.year < t1)]
    out = s[((s.year >= t0 - pad) & (s.year < t0)) | ((s.year >= t1) & (s.year < t1 + pad))]
    rows = []
    for ser, g in inn.groupby("series"):
        o = out[out.series == ser]
        if len(g) < min_n or len(o) < min_n:
            continue
        d = g.r.mean() - o.r.mean()
        se = np.sqrt(g.r.var(ddof=1) / len(g) + o.r.var(ddof=1) / len(o))
        rows.append(dict(series=ser, n_in=len(g), n_out=len(o), shift=d, se=se))
    R = pd.DataFrame(rows)
    flagged = float(np.mean(inn.aflags.fillna(0).values > 0)) if len(inn) else np.nan
    if len(R) == 0:
        return dict(n_series=0, frac_flagged_in=flagged), R
    w = 1 / R.se ** 2
    mean = float((w * R["shift"]).sum() / w.sum())
    c2 = float((w * (R["shift"] - mean) ** 2).sum())
    return dict(n_series=len(R), shift_wmean=mean, shift_wse=float(w.sum() ** -0.5),
                n_series_2sig_same_sign=int(((R["shift"] / R.se > 2) if mean > 0 else (R["shift"] / R.se < -2)).sum()),
                n_families_2sig=families_2sig(R, mean),
                chi2_homog=c2, p_homog=float(chi2.sf(c2, max(len(R) - 1, 1))) if len(R) > 1 else np.nan,
                frac_flagged_in=flagged), R


def detfrac(df, star, t0, t1, margin=0.75):
    """For fadings carried by non-detections: on plates deep enough to see the star at its null brightness
    (limit - mu0 >= margin), compare the detection fraction inside the window with the same series' fraction
    within max(T, 5) yr outside it. Under 'no change' the in-window detections per series are binomial with the
    out-of-window rate; returns the pooled observed/expected counts, a z-score of the deficit, and the number of
    series with an individual deficit at p < 0.01."""
    from scipy.stats import binom
    T = t1 - t0
    pad = max(T, 5.0)
    s = df[(df.star == star)]
    s = s[(s.limiting_mag_local - s.mu0) >= margin]
    inn = s[(s.year >= t0) & (s.year < t1)]
    out = s[((s.year >= t0 - pad) & (s.year < t0)) | ((s.year >= t1) & (s.year < t1 + pad))]
    obs = exp = var = 0.0
    n_in = nser = nsig = 0
    for ser, g in inn.groupby("series"):
        o = out[out.series == ser]
        if len(o) < 4:
            continue
        q = np.clip((o.cens == 0).mean(), 0.02, 0.98)
        k = int((g.cens == 0).sum())
        obs, exp, var, n_in, nser = obs + k, exp + len(g) * q, var + len(g) * q * (1 - q), n_in + len(g), nser + 1
        nsig += int(binom.cdf(k, len(g), q) < 0.01)
    return dict(df_series=nser, df_n_deep_in=n_in, df_det_obs=obs, df_det_exp=round(exp, 1),
                df_z=(obs - exp) / np.sqrt(var) if var > 0 else np.nan, df_series_sig=nsig)


def neighbours(df, star, t0, t1, k=8):
    """Local-calibration test: residuals of the k nearest stars (on the sky) on the very plates where the candidate
    is detected. nb_shift = mean over neighbours of (in-window mean - out-of-window mean); diff_shift = same for the
    plate-by-plate differential r_cand - mean_k r_nb. A local zero-point error moves the neighbours with the
    candidate (nb_shift ~ shift, diff_shift ~ 0); a change of the star survives in diff_shift."""
    T = t1 - t0
    pad = max(T, 5.0)
    pos = df.groupby("star")[["ra", "dec"]].first()
    c = pos.loc[star]
    dra = (pos.ra - c.ra) * np.cos(np.radians(c.dec))
    dist = np.hypot(dra, pos.dec - c.dec).drop(star)
    nb = dist.nsmallest(k).index
    g = df[(df.cens == 0)]
    win = lambda y: (y >= t0) & (y < t1)
    near = lambda y: ((y >= t0 - pad) & (y < t0)) | ((y >= t1) & (y < t1 + pad))
    s = g[(g.star == star) & (win(g.year) | near(g.year))].set_index("plate")
    R = g[g.star.isin(nb) & g.plate.isin(s.index)].pivot_table(index="plate", columns="star", values="r")
    if not len(s):  # no good detection of the candidate in or near the window (e.g. a fade of non-detections)
        return dict(nb_k=len(nb), nb_sep_arcmin=float(dist[nb].max() * 60), nb_shift=np.nan, nb_se=np.nan,
                    diff_shift=np.nan, diff_se=np.nan)
    R = R.reindex(s.index)
    nbm = R.mean(axis=1)
    inn = win(s.year).values
    out = near(s.year).values

    def shift(v):
        v = pd.Series(v.values if hasattr(v, "values") else v)
        a, b = v[inn].dropna(), v[out].dropna()
        if len(a) < 3 or len(b) < 3:
            return np.nan, np.nan
        return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))

    ns, nse = shift(nbm)
    ds, dse = shift(s.r.values - nbm.values)
    return dict(nb_k=len(nb), nb_sep_arcmin=float(dist[nb].max() * 60), nb_shift=ns, nb_se=nse,
                diff_shift=ds, diff_se=dse)


def bimodal(df, star, t0, t1, D, tol=0.4):
    """Blend / misidentification test for large shifts: a star that really changes by D sits at the new level on
    every plate of the window, whereas a neighbour picked up on some plates gives two levels (0 and ~D) at the
    same time, alternating from plate to plate. Returns the fractions of in-window good residuals within tol of
    0 and of D (relative to the star's median out-of-window residual) and those of the whole light curve."""
    s = df[(df.star == star) & (df.cens == 0)]
    w = (s.year >= t0) & (s.year < t1)
    base = s.r[~w].median()
    r = s.r - base
    f = lambda m, lvl: float(np.mean(np.abs(r[m] - lvl) < tol)) if m.sum() else np.nan
    beyond = np.sign(D) * r > abs(D) / 2      # past the half-way level, towards D
    g = lambda m: float(beyond[m].mean()) if m.sum() else np.nan
    return dict(bm_at0_in=f(w, 0.0), bm_atD_in=f(w, D), bm_atD_out=f(~w, D),
                bm_half_in=g(w), bm_half_out=g(~w), bm_n_half_out=int(beyond[~w].sum()),
                **simultaneity(s, w, D))


def simultaneity(s, w, D, min_n=4, minority=0.25):
    """Two levels at the same epoch? A blend / misidentification puts the target at two levels (m_in and
    m_in - D) on plates of the same season; a real change of the star occupies them one after the other (a box
    event and its recovery, or the complement window of one). Every good detection is assigned to the nearer of
    the two levels; a 1-yr bin with >= min_n detections is 'mixed' if the minority level holds >= `minority` of
    them. bm_mixed_frac = fraction of the window's detections that lie in mixed years, counting all detections of
    each year the window touches (a step or box event: only its transition year(s); a blend: most years).
    Reported only, not used by verdict(): patrol-camera misidentifications often dominate the window's plates
    with few fine-series plates in the same years, so the fraction stays low for them as well."""
    lvl_in = s.r[w].median()
    other = (np.abs(s.r - (lvl_in - D)) < np.abs(s.r - lvl_in)).values
    yb = np.floor(s.year.values)
    n_mix = n_tot = 0
    for y in np.unique(yb[w.values]):
        m = yb == y
        if m.sum() < min_n:
            continue
        n_tot += m.sum()
        fo = other[m].mean()
        if min(fo, 1 - fo) >= minority:
            n_mix += m.sum()
    return dict(bm_mixed_frac=float(n_mix / n_tot) if n_tot else np.nan)


def star_shifts(df, t0, t1, min_n=4):
    """check()'s statistic for every star at once: inverse-variance weighted mean over series of
    (mean r in [t0, t1)) - (mean r within max(T, 5) yr outside), good detections only."""
    pad = max(t1 - t0, 5.0)
    g = df[df.cens == 0]
    inn = g[(g.year >= t0) & (g.year < t1)]
    out = g[((g.year >= t0 - pad) & (g.year < t0)) | ((g.year >= t1) & (g.year < t1 + pad))]
    a = inn.groupby(["star", "series"]).r.agg(["mean", "var", "count"])
    b = out.groupby(["star", "series"]).r.agg(["mean", "var", "count"])
    j = a.join(b, lsuffix="_i", rsuffix="_o", how="inner")
    j = j[(j.count_i >= min_n) & (j.count_o >= min_n)]
    j["d"] = j.mean_i - j.mean_o
    j["w"] = 1 / (j.var_i / j.count_i + j.var_o / j.count_o)
    j["dw"] = j.d * j.w
    t = j.groupby("star")[["dw", "w"]].sum()
    return t.dw / t.w


def peers(df, star, t0, t1, shift, dmag=0.6):
    """Field-wide systematic test: the same series-weighted shift for all stars within dmag of the candidate's
    reference magnitude, same window. A change of the star is an outlier among its peers; a calibration effect
    of that magnitude range / epoch is shared. peer_frac = fraction of peers with a same-sign shift at least as
    large; peer_z = (shift - median) / (1.4826 MAD)."""
    info = df.groupby("star").refmag.first()
    m0 = info.get(star, np.nan)
    sh = star_shifts(df, t0, t1).drop(star, errors="ignore")
    sh = sh[(info.reindex(sh.index) - m0).abs() < dmag]
    if len(sh) < 5 or not np.isfinite(shift):
        return dict(peer_n=len(sh), peer_med=np.nan, peer_sd=np.nan, peer_z=np.nan, peer_frac=np.nan)
    med = float(sh.median())
    sd = float(1.4826 * np.median(np.abs(sh - med)))
    return dict(peer_n=len(sh), peer_med=med, peer_sd=sd, peer_z=(shift - med) / max(sd, 1e-3),
                peer_frac=float(np.mean(np.sign(shift) * sh >= abs(shift))))


def series_psf(data_dir, fname, sid):
    """Median image FWHM [arcsec] per series for this star, from its raw DASCH light curve."""
    fn = f"{data_dir}/{fname}/lc_{sid}.json.gz"
    if not os.path.exists(fn):
        return {}
    lc = json.load(gzip.open(fn))
    h = lc[0].split(",")
    d = pd.DataFrame([l.split(",") for l in lc[1:]], columns=h)
    d["fw"] = pd.to_numeric(d.fwhm_deg, errors="coerce") * 3600
    return d.groupby("series").fw.median().dropna().to_dict()


def blend_risk(df, star, R, fwhm, r1=60.0, r2=120.0):
    """Neighbour flux within r1/r2 arcsec (catalogued field stars, relative to the candidate) and the weighted
    slope of the per-series shifts against the series' image size (per 100"). A blend that comes and goes with
    the PSF gives a shift that depends on image size; a real change does not."""
    pos = df.groupby("star")[["ra", "dec", "refmag"]].first()
    c = pos.loc[star]
    sep = np.hypot((pos.ra - c.ra) * np.cos(np.radians(c.dec)), pos.dec - c.dec) * 3600
    o = pos[(sep > 1.0)]
    f = 10 ** (-0.4 * (o.refmag - c.refmag))
    out = dict(nb_flux_60=float(f[sep[o.index] < r1].sum()), nb_flux_120=float(f[sep[o.index] < r2].sum()),
               psf_slope=np.nan, psf_slope_z=np.nan, fwhm_range=np.nan)
    if len(R) >= 3 and fwhm:
        R = R.assign(fw=R.series.map(fwhm)).dropna(subset=["fw"])
        if len(R) >= 3 and R.fw.max() - R.fw.min() > 20:
            w = 1 / R.se ** 2
            x = R.fw / 100.0
            xm = (w * x).sum() / w.sum()
            sxx = (w * (x - xm) ** 2).sum()
            b = (w * (x - xm) * R["shift"]).sum() / sxx
            out.update(psf_slope=float(b), psf_slope_z=float(b * np.sqrt(sxx)), fwhm_range=float(R.fw.max() - R.fw.min()))
    return out


def verdict(c):
    """Rule-based class of a vetted candidate (see docs/notes.md)."""
    big = abs(c.D) >= 0.7
    ns, n2 = c.get("n_series", 0), c.get("n_series_2sig_same_sign", 0)
    if big and ns == 0:
        # too few detections inside the window for a per-series shift: the score is carried by non-detections
        if c.D < 0:
            return "too few detections per series"
        return "fade carried by non-detections" + ("; detections at baseline" if c.get("bm_half_in", 1) < 0.5 else "")
    if big and ((c.get("bm_half_in", 1) <= 0.85 and c.get("bm_at0_in", 0) >= 0.1)
                or c.get("bm_n_half_out", 0) >= 10) and not (n2 >= 3 and n2 >= ns - 1):
        # strong coherence across independent telescopes overrides it: a real event whose depth varies within
        # the window (YZ Cep 1925-41: 6/6 series fainter at > 2 sigma, mixed fraction 0.5) also shows two levels
        # two levels, and at the same epochs (a box event's recovery also puts plates at the other level)
        return "blend/misID: two levels"
    if ns >= 2 and n2 >= 2 and (c.get("p_homog", 0) > 0.01 or n2 == ns):
        nf = c.get("n_families_2sig", n2)
        if np.isfinite(nf) and nf < 2:
            return "single instrument family (Damon patrol)"
        nb, nbse, sh = c.get("nb_shift", 0), c.get("nb_se", np.inf), c.get("shift_wmean", 0)
        if np.sign(nb) == np.sign(sh) and abs(nb) > 2 * nbse and abs(nb) > 0.5 * abs(sh):
            return "local zero-point"
        pz = c.get("peer_z", np.inf)
        if c.get("peer_frac", 0) > 0.05 or (np.isfinite(pz) and abs(pz) < 3):
            return "field-wide systematic (peers shift alike)"
        if abs(c.get("psf_slope_z", 0)) > 3 and np.sign(c.get("psf_slope", 0)) == -np.sign(sh):
            return "PSF-dependent blend (shift shrinks with image size)"
        if c.get("nb_flux_60", 0) >= 0.1:
            return "multi-series consistent; blend risk: pixel check"
        return "multi-series consistent"
    if ns <= 1:
        return "single series"
    return "series-inconsistent"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("data_dir")
    ap.add_argument("hm_dir")
    ap.add_argument("out")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--unflagged", action="store_true", help="only candidates without quality flags")
    o = ap.parse_args()
    C = pd.read_csv(o.candidates)
    if o.unflagged:
        C = C[C.flag.isna() | (C.flag == "")]
    C = C.head(o.top)
    res, cache = [], {}
    for _, c in C.iterrows():
        if c.fname not in cache:
            cache = {c.fname: residuals(f"{o.data_dir}/{c.fname}.parquet", f"{o.hm_dir}/{c.fname}")}
        summ, R = check(cache[c.fname], c.sid, c.t0, c.t1)
        summ.update(detfrac(cache[c.fname], c.sid, c.t0, c.t1))
        summ.update(neighbours(cache[c.fname], c.sid, c.t0, c.t1))
        summ.update(bimodal(cache[c.fname], c.sid, c.t0, c.t1, c.D))
        summ.update(peers(cache[c.fname], c.sid, c.t0, c.t1, summ.get("shift_wmean", np.nan)))
        summ.update(blend_risk(cache[c.fname], c.sid, R, series_psf(o.data_dir, c.fname, c.sid)))
        res.append(dict(star=c.star, fname=c.fname, t0=c.t0, t1=c.t1, D=c.D, S_clean=c.S_clean, **summ))
        if len(R):
            print(f"{c.star} {c.t0:.1f}-{c.t1:.1f} D={c.D:+.2f}:  " + "  ".join(
                f"{r.series}:{r['shift']:+.2f}+-{r.se:.2f}(n={r.n_in})" for _, r in R.iterrows()), flush=True)
    out = pd.DataFrame(res)
    out["verdict"] = [verdict(r) for _, r in out.iterrows()]
    out.to_csv(o.out, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
