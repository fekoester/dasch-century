"""Fast DASCH DR7 light-curve -> columnar table conversion (no astropy).

One row per (star, plate-solution). Censoring scheme (see NOTES.md):
  * good detection : magcal_magdep present, no BAD_AFLAGS, not CLOSE_TO_LIMITING
                     -> observed m, err
  * CLOSE_TO_LIMITING detection (lim - m < 0.5, a cut on the *observed* value)
                     -> censored: m_obs > lim - 0.5
  * non-detection  -> censored: m_obs > lim
  * detections with other BAD_AFLAGS -> dropped (value-independent quality cuts)

Usage: python -m dasch_century.prep <field_dir> [<field_dir> ...] <out.parquet>
"""
import glob
import gzip
import json
import sys

import numpy as np
import pandas as pd

# daschlab "standard rejections" minus CLOSE_TO_LIMITING, which we model as censoring
HIGH_BACKGROUND, LARGE_ISO_RMS, LARGE_LOCAL_SMOOTH_RMS = 1 << 6, 1 << 11, 1 << 12
CLOSE_TO_LIMITING, BIN_DRAD_UNKNOWN = 1 << 13, 1 << 15
BAD_AFLAGS = HIGH_BACKGROUND | LARGE_ISO_RMS | LARGE_LOCAL_SMOOTH_RMS | BIN_DRAD_UNKNOWN
CTL_MARGIN = 0.5

COLS = ["date_jd", "series", "plate_number", "mosaic_number", "solution_number",
        "limiting_mag_local", "magcal_magdep", "magcal_local_rms", "aflags", "bflags",
        "x_image", "y_image", "plate_center_dist_deg"]


def parse_lc(raw):
    h = raw[0].split(",")
    idx = [h.index(c) for c in COLS]
    rows = [l.split(",") for l in raw[1:]]
    df = pd.DataFrame([[r[i] for i in idx] for r in rows], columns=COLS)
    for c in COLS:
        if c != "series":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def field_table(field):
    ref = json.load(open(f"{field}/refcat.json"))
    meta = {(r["gsc_bin_index"], r["ref_number"]): r for r in ref["rows"]}
    out = []
    for fn in sorted(glob.glob(f"{field}/lc_*.json.gz")):
        gsc, refn = fn.split("lc_")[1][:-8].split("_")
        with gzip.open(fn, "rt") as f:
            df = parse_lc(json.load(f))
        r = meta[(gsc, refn)]
        df["star"] = f"{gsc}_{refn}"
        df["ra"], df["dec"] = float(r["ra_deg"]), float(r["dec_deg"])
        df["refmag"] = float(r["stdmag"])
        c = float(r["color"])
        df["color"] = c if c < 50 else np.nan
        out.append(df)
    return pd.concat(out, ignore_index=True)


def finalize(df):
    df = df[np.isfinite(df.limiting_mag_local) & np.isfinite(df.date_jd)].copy()
    af = df.aflags.fillna(0).astype(np.int64)
    det = np.isfinite(df.magcal_magdep)
    bad = det & ((af & BAD_AFLAGS) > 0)
    ctl = det & ~bad & ((af & CLOSE_TO_LIMITING) > 0)
    df = df[~bad]
    det, ctl = det[~bad], ctl[~bad]
    good = det & ~ctl
    df["cens"] = (~good).astype(np.int8)
    # censoring threshold: observed magnitude is known to be fainter than L
    df["L"] = np.where(ctl, df.limiting_mag_local - CTL_MARGIN, df.limiting_mag_local)
    df["m"] = np.where(good, df.magcal_magdep, np.nan)
    df["err"] = np.where(good, df.magcal_local_rms, np.nan)
    df["year"] = 2000.0 + (df.date_jd - 2451545.0) / 365.25
    df["plate"] = (df.series + df.plate_number.astype(int).astype(str).str.zfill(5) + "_"
                   + df.mosaic_number.astype(int).astype(str) + "_" + df.solution_number.astype(int).astype(str))
    keep = ["star", "plate", "series", "year", "m", "err", "cens", "L", "limiting_mag_local",
            "aflags", "x_image", "y_image", "plate_center_dist_deg", "refmag", "color", "ra", "dec"]
    return df[keep].reset_index(drop=True)


if __name__ == "__main__":
    *fields, out = sys.argv[1:]
    df = finalize(pd.concat([field_table(f) for f in fields], ignore_index=True))
    df.to_parquet(out)
    print(f"{len(df)} rows, {df.star.nunique()} stars, {df.plate.nunique()} plates, "
          f"{(df.cens == 0).sum()} good detections, {(df.cens == 1).sum()} censored")
