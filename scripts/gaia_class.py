"""Astrophysical class of candidates from Gaia DR3: known variable classes explain many real, non-anomalous events.

For each candidate star the position is the median catalogue-corrected position of its DASCH light curve; the
brightest Gaia DR3 source within 5" (G < 16) is taken, with:
  ruwe, parallax, bp_rp;                                            (astrometric binarity, distance, colour)
  ESP-ELS emission-line class + Halpha EW (beStar: decade-scale disc episodes of 0.1-0.5 mag);
  ESP-HS teff/spectral type; GSP-Phot teff/logg;
  vari_classifier_result best_class (Gaia's own variability class).
Writes a `known_class` column: be_star / emission_line:<label> / gaia_variable:<class> /
active_dwarf_candidate (Gaia VARIABLE, GSP-Phot Teff < 5300 K, logg > 4.2: spotted young K/M dwarf) / "".

Usage: python scripts/gaia_class.py <vet.csv> <data_dir> <out.csv>
"""
import argparse
import sys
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
    """One joined query per star (the archive can take ~1 min per query)."""
    q = f"""SELECT TOP 1 g.source_id, g.phot_g_mean_mag, g.bp_rp, g.parallax, g.parallax_error, g.ruwe,
      g.phot_variable_flag, DISTANCE(POINT(g.ra,g.dec),POINT({ra},{dec}))*3600 AS sep,
      a.classlabel_espels, a.classprob_espels_bestar, a.ew_espels_halpha, a.teff_esphs, a.spectraltype_esphs,
      a.teff_gspphot, a.logg_gspphot, v.best_class_name, v.best_class_score
      FROM gaiadr3.gaia_source g LEFT JOIN gaiadr3.astrophysical_parameters a ON a.source_id=g.source_id
      LEFT JOIN gaiadr3.vari_classifier_result v ON v.source_id=g.source_id
      WHERE 1=CONTAINS(POINT(g.ra,g.dec),CIRCLE({ra},{dec},{5 / 3600})) AND g.phot_g_mean_mag<16
      ORDER BY g.phot_g_mean_mag"""
    g = tap(q)
    if g is None:  # the archive failed (e.g. 503), as opposed to "no Gaia source within 5 arcsec"
        raise RuntimeError("Gaia TAP query failed")
    if not len(g):
        return {}
    return g.iloc[0].to_dict()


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
        try:
            c = classify(ra, dec)
        except RuntimeError as e:  # write nothing, so the field is retried later rather than marked done
            sys.exit(f"{r.star}: {e}; no output written")
        c.update(star=r.star, ra=ra, dec=dec)
        c["known_class"] = known_class(c)
        rows.append(c)
        print(f"{r.star} {ra:.5f} {dec:+.5f} G={c.get('phot_g_mean_mag', np.nan):.2f} "
              f"ruwe={c.get('ruwe', np.nan):.2f} class={c['known_class'] or '-'}", flush=True)
    pd.DataFrame(rows).to_csv(o.out, index=False)


if __name__ == "__main__":
    main()
