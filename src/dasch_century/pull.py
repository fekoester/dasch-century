"""Download DASCH DR7 light curves (APASS refcat) for all stars brighter than MAGLIM in a cone.

Usage: python -m dasch_century.pull RA_DEG DEC_DEG RADIUS_ARCSEC MAGLIM OUTDIR

Writes OUTDIR/refcat.json and one OUTDIR/lc_<gsc_bin_index>_<ref_number>.json.gz per star.
Already-downloaded stars are skipped, so the command can be re-run to resume.
The public API caps the cone radius below 1 degree.
"""
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from daschlab.apiclient import ApiClient

N_THREADS = 4  # be polite to the public API


def query_refcat(client, ra, dec, radius_arcsec, maglim):
    cat = client.invoke("/dasch/dr7/querycat",
                        {"refcat": "apass", "ra_deg": ra, "dec_deg": dec, "radius_arcsec": radius_arcsec})
    if not isinstance(cat, list):
        raise RuntimeError(f"querycat failed: {cat!r}")
    header = cat[0].split(",")
    rows = [dict(zip(header, line.split(","))) for line in cat[1:]]
    return header, [r for r in rows if float(r["stdmag"]) < maglim]


def fetch_lc(client, row, out):
    fn = f"{out}/lc_{row['gsc_bin_index']}_{row['ref_number']}.json.gz"
    if os.path.exists(fn):
        return 0
    for attempt in range(4):
        try:
            lc = client.invoke("/dasch/dr7/lightcurve", {"refcat": "apass",
                                                         "gsc_bin_index": int(row["gsc_bin_index"]),
                                                         "ref_number": int(row["ref_number"])})
            if isinstance(lc, list):
                with gzip.open(fn, "wt") as f:
                    json.dump(lc, f)
                return 1
            print("bad", row["ref_number"], str(lc)[:120], flush=True)
        except Exception as e:  # noqa: BLE001
            print("err", row["ref_number"], e, flush=True)
        time.sleep(2 ** attempt)
    return -1


def main(ra, dec, radius_arcsec, maglim, out):
    os.makedirs(out, exist_ok=True)
    client = ApiClient()
    header, rows = query_refcat(client, ra, dec, radius_arcsec, maglim)
    with open(f"{out}/refcat.json", "w") as f:
        json.dump({"header": header, "rows": rows}, f)
    print(f"{len(rows)} stars", flush=True)
    t0, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(N_THREADS) as ex:
        for i, status in enumerate(ex.map(lambda r: fetch_lc(client, r, out), rows)):
            done += status == 1
            failed += status == -1
            if i % 50 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", done, "failed", failed, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]), float(a[1]), float(a[2]), float(a[3]), a[4])
