"""Astrophysical class of candidates from Gaia DR3: known variable classes explain many real, non-anomalous events.

For each candidate star the position is the median catalogue-corrected position of its DASCH light curve; the
brightest Gaia DR3 source within 5" (G < 16) is taken, with:
  ruwe, parallax, bp_rp;                                            (astrometric binarity, distance, colour)
  ESP-ELS emission-line class + Halpha EW (beStar: decade-scale disc episodes of 0.1-0.5 mag);
  ESP-HS teff/spectral type; GSP-Phot teff/logg;
  vari_classifier_result best_class (Gaia's own variability class), vari_summary std_dev_mag_g_fov.
Writes a `known_class` column: be_star / emission_line:<label> / gaia_variable:<class> /
active_dwarf_candidate (Gaia VARIABLE, GSP-Phot Teff < 5300 K, logg > 4.2: spotted young K/M dwarf) / "".

Usage: python scripts/gaia_class.py <vet.csv> <data_dir> <out.csv>
"""
import argparse
import gzip
import json
import time

import numpy as np
import pandas as pd
import requests

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"


def tap(q, tries=4):
    for k in range(tries):
        try:
            r = requests.post(TAP, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=120)
            if r.ok and not r.text.startswith("<"):
                from io import StringIO
                return pd.read_csv(StringIO(r.text))
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return None


def position(data_dir, fname, sid):
    d = json.load(gzip.open(f"{data_dir}/{fname}/lc_{sid}.json.gz"))
    h = d[0].split(",")
    ia, idc = h.index("ra_cat_corrected"), h.index("dec_cat_corrected")
    rows = [r.split(",") for r in d[1:]]
    ra = [float(r[ia]) for r in rows if r[ia] not in ("", "null")]
    de = [float(r[idc]) for r in rows if r[idc] not in ("", "null")]
    return float(np.median(ra)), float(np.median(de))


def classify(ra, dec):
    q = f"""SELECT TOP 1 g.source_id, g.phot_g_mean_mag, g.bp_rp, g.parallax, g.parallax_error, g.ruwe,
      g.phot_variable_flag, DISTANCE(POINT(g.ra,g.dec),POINT({ra},{dec}))*3600 AS sep,
      a.classlabel_espels, a.classprob_espels_bestar, a.ew_espels_halpha, a.teff_esphs, a.spectraltype_esphs,
      a.teff_gspphot, a.logg_gspphot
      FROM gaiadr3.gaia_source g LEFT JOIN gaiadr3.astrophysical_parameters a ON a.source_id=g.source_id
      WHERE 1=CONTAINS(POINT(g.ra,g.dec),CIRCLE({ra},{dec},{5 / 3600})) AND g.phot_g_mean_mag<16
      ORDER BY g.phot_g_mean_mag"""
    g = tap(q)
    if g is None or not len(g):
        return {}
    out = g.iloc[0].to_dict()
    sid = int(out["source_id"])
    v = tap(f"SELECT best_class_name, best_class_score FROM gaiadr3.vari_classifier_result WHERE source_id={sid}")
    if v is not None and len(v):
        out.update(v.iloc[0].to_dict())
    s = tap(f"SELECT std_dev_mag_g_fov, num_selected_g_fov FROM gaiadr3.vari_summary WHERE source_id={sid}")
    if s is not None and len(s):
        out.update(s.iloc[0].to_dict())
    return out


def known_class(o):
    lab = str(o.get("classlabel_espels") or "")
    if lab == "beStar":
        return "be_star"
    if lab and lab != "nan":
        return f"emission_line:{lab}"
    bc = o.get("best_class_name")
    if isinstance(bc, str):
        return f"gaia_variable:{bc}"
    if o.get("phot_variable_flag") == "VARIABLE" and (o.get("teff_gspphot") or 1e4) < 5300 \
            and (o.get("logg_gspphot") or 0) > 4.2:
        return "active_dwarf_candidate"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vet"); ap.add_argument("data_dir"); ap.add_argument("out")
    o = ap.parse_args()
    V = pd.read_csv(o.vet)
    rows = []
    for _, r in V.iterrows():
        sid = r.star.split(":", 1)[1]
        ra, dec = position(o.data_dir, r.fname, sid)
        c = classify(ra, dec)
        c.update(star=r.star, ra=ra, dec=dec)
        c["known_class"] = known_class(c)
        rows.append(c)
        print(f"{r.star} {ra:.5f} {dec:+.5f} G={c.get('phot_g_mean_mag', np.nan):.2f} "
              f"ruwe={c.get('ruwe', np.nan):.2f} class={c['known_class'] or '-'}", flush=True)
    pd.DataFrame(rows).to_csv(o.out, index=False)


if __name__ == "__main__":
    main()
