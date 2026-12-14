"""Step-3 baseline statistics for a DASCH DR7 field (no deep learning).

For every star in a pulled field:
  * detections after daschlab's standard AFLAGS rejections
  * ensemble plate zero-point z_p = median_i (m_ip - mbar_i) over all field stars on plate p
    (the cheapest version of the plate-level latent), plus a per-plate robust scatter s_p
  * robust (Huber) secular slopes in mag/century:
        b_raw      : m = a + b t
        b_zp       : m - z_p = a + b t
        b_ser      : m - z_p = a + b t + delta_series   (within-series slope)
  * single change point in the mean of the zp-corrected residuals (BIC gain)
  * missed-detection rate: fraction of plates with limiting_mag_local > mbar + 1 (star should be
    easily visible) where the star was NOT detected, early (<1953) vs late (>=1953)

Usage: python -m dasch_century.baseline <field_dir> <out_csv>
"""
import contextlib
import glob
import gzip
import io
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
from daschlab.lightcurves import Lightcurve  # noqa: E402
from daschlab.photometry import _postproc_phot_table, _tabulate_phot_data  # noqa: E402

T0 = 1940.0  # pivot year; t is measured in centuries from T0
MENZEL = 1953.0


def load(fn):
    with gzip.open(fn, "rt") as f:
        raw = json.load(f)
    lc = _postproc_phot_table(Lightcurve, _tabulate_phot_data(raw))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        lc.apply_standard_rejections()
    lc = lc.drop.rejected(verbose=False)
    m = lc["magcal_magdep"]
    det = ~np.asarray(m.mask) if hasattr(m, "mask") else np.isfinite(np.asarray(m))
    df = pd.DataFrame({
        "year": lc["time"].jyear,
        "plate": [f"{s}{int(n):05d}_{int(e)}" for s, n, e in zip(lc["series"], lc["platenum"], lc["expnum"])],
        "series": np.asarray(lc["series"]).astype(str),
        "mag": np.where(det, np.asarray(m.filled(np.nan) if hasattr(m, "filled") else m, float), np.nan),
        "err": np.asarray(lc["magcal_local_rms"].filled(np.nan) if hasattr(lc["magcal_local_rms"], "filled") else lc["magcal_local_rms"], float),
        "lim": np.asarray(lc["limiting_mag_local"].filled(np.nan) if hasattr(lc["limiting_mag_local"], "filled") else lc["limiting_mag_local"], float),
        "det": det,
    })
    return df.dropna(subset=["year", "lim"])


def huber_slope(y, X):
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return r.params[1], r.bse[1]


def changepoint(y, t, min_seg=30):
    """Best single mean-shift; returns (year, delta, BIC gain) on robustly-scaled residuals."""
    o = np.argsort(t); y, t = y[o], t[o]
    n = len(y)
    if n < 2 * min_seg:
        return np.nan, np.nan, 0.0
    sig = 1.4826 * np.median(np.abs(y - np.median(y)))
    yc = np.clip((y - np.median(y)) / max(sig, 1e-3), -4, 4)  # winsorized z-scores
    c = np.cumsum(yc); c2 = c[-1]
    k = np.arange(min_seg, n - min_seg)
    # RSS reduction of a two-mean model vs one mean
    gain = c[k - 1] ** 2 / k + (c2 - c[k - 1]) ** 2 / (n - k) - c2 ** 2 / n
    j = np.argmax(gain)
    kk = k[j]
    delta = (np.median(y[kk:]) - np.median(y[:kk]))
    return t[kk], delta, gain[j] - 2 * np.log(n)  # BIC penalty for 2 extra params


def main(field, out):
    files = sorted(glob.glob(f"{field}/lc_*.json.gz"))
    lcs = {}
    for fn in files:
        try:
            df = load(fn)
        except Exception as e:  # noqa: BLE001
            print("skip", fn, e)
            continue
        if df["det"].sum() >= 100:
            lcs[fn.split("lc_")[1][:-8]] = df
    print(f"{len(lcs)} stars with >=100 good detections")

    # --- ensemble plate zero-points -----------------------------------------------------------
    allr = []
    for sid, df in lcs.items():
        d = df[df.det]
        allr.append(pd.DataFrame({"sid": sid, "plate": d.plate, "res": d.mag - d.mag.median()}))
    allr = pd.concat(allr)
    g = allr.groupby("plate")["res"]
    zp = g.median().where(g.size() >= 8)  # need >=8 comparison stars on the plate
    zp_s = g.apply(lambda r: 1.4826 * np.median(np.abs(r - r.median()))).where(g.size() >= 8)
    print(f"plates with zp: {zp.notna().sum()} / {len(zp)}; median |zp| = {zp.abs().median():.3f}; "
          f"median plate scatter = {zp_s.median():.3f}")

    rows = []
    for sid, df in lcs.items():
        d = df[df.det].copy()
        # leave-one-out would be cleaner; with >=8 stars/plate the self-contribution to a median is small
        d["zp"] = d.plate.map(zp)
        d = d.dropna(subset=["zp"])
        if len(d) < 100:
            continue
        t = (d.year.values - T0) / 100.0
        y_raw, y = d.mag.values, d.mag.values - d.zp.values
        X = sm.add_constant(t)
        b_raw, e_raw = huber_slope(y_raw, X)
        b_zp, e_zp = huber_slope(y, X)
        ser = d.series.values
        keep = [k for k in np.unique(ser) if (ser == k).sum() >= 15]
        s = np.isin(ser, keep)
        D = np.stack([(ser[s] == k).astype(float) for k in keep[1:]], 1) if len(keep) > 1 else np.zeros((s.sum(), 0))
        b_ser, e_ser = huber_slope(y[s], np.column_stack([np.ones(s.sum()), t[s], D]))
        cp_year, cp_delta, cp_gain = changepoint(y, d.year.values)
        mbar = np.median(y)
        easy = df.lim > mbar + 1.0
        early, late = easy & (df.year < MENZEL), easy & (df.year >= MENZEL)
        miss_e = 1 - df.det[early].mean() if early.sum() > 20 else np.nan
        miss_l = 1 - df.det[late].mean() if late.sum() > 20 else np.nan
        rows.append(dict(sid=sid, n=len(d), mbar=mbar, rms=1.4826 * np.median(np.abs(y - mbar)),
                         b_raw=b_raw, z_raw=b_raw / e_raw, b_zp=b_zp, z_zp=b_zp / e_zp,
                         b_ser=b_ser, z_ser=b_ser / e_ser, cp_year=cp_year, cp_delta=cp_delta,
                         cp_gain=cp_gain, miss_early=miss_e, miss_late=miss_l,
                         yr_min=d.year.min(), yr_max=d.year.max()))
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    zp.rename("zp").to_frame().assign(scatter=zp_s).to_csv(out.replace(".csv", "_platezp.csv"))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
