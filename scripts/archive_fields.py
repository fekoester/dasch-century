"""Phase-1 field selection: stratified random cone centres, ranked by DASCH plate depth/coverage.

Cells: |b| in (0-5, 5-15, 15-40, 40-90) deg x Dec in (>= +60, 0..+60, -40..0). In every cell N_CAND random
centres (fixed seed) at least MIN_SEP deg from each other and from existing fields; for each the number of
DASCH exposures with limMagApass >= 14.5 (deep enough for B < 14 stars) from /dasch/dr7/queryexps.
Keeps the K per cell with the most deep exposures, among centres with >= MIN_EXP exposures in total
(every position tested had 5.6k-35k), then fills up to --total with the next deepest overall.

Usage: python scripts/archive_fields.py <existing_centres.csv> <out.csv> [--per-cell 4] [--cand 6] [--seed 1] [--total 50]
       [--reuse] [--prefix p2]   (re-rank <out>_all.csv without new queries)
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from daschlab.apiclient import ApiClient

B_BINS = [(0, 5), (5, 15), (15, 40), (40, 90)]
D_BINS = [(60, 89), (0, 60), (-40, 0)]
MIN_SEP, MIN_EXP, LIM = 3.0, 5000, 14.5


def useful_exposures(client, ra, dec):
    for a in range(3):
        try:
            r = client.invoke("/dasch/dr7/queryexps", {"ra_deg": float(ra), "dec_deg": float(dec)})
            h = r[0].split(",")
            i = h.index("limMagApass")
            lim = np.array([float(x.split(",")[i]) if x.split(",")[i] else np.nan for x in r[1:]])
            return int(np.sum(lim >= LIM)), len(r) - 1
        except Exception as e:  # noqa: BLE001
            print("queryexps fail", ra, dec, e, file=sys.stderr)
    return -1, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("existing"); ap.add_argument("out")
    ap.add_argument("--per-cell", type=int, default=4); ap.add_argument("--cand", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--total", type=int, default=50)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--prefix", default="p1", help="field-name prefix (p1, p2, ...)")
    o = ap.parse_args()
    if o.reuse:
        return select(pd.read_csv(o.out.replace(".csv", "_all.csv")), o)
    ex = pd.read_csv(o.existing)
    rng = np.random.default_rng(o.seed)
    unit = lambda ra, dec: np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
                                 np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
    taken = unit(ex.ra.values, ex.dec.values)
    cmin = np.cos(np.radians(MIN_SEP))
    cands = []
    for d0, d1 in D_BINS:
        # vectorised: uniform-in-area draws in the Dec band, then a greedy minimum-separation pass per |b| cell
        ra = rng.uniform(0, 360, 200000)
        dec = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(d0)), np.sin(np.radians(d1)), ra.size)))
        gal = SkyCoord(ra * u.deg, dec * u.deg).galactic
        b, l = gal.b.deg, gal.l.deg
        for b0, b1 in B_BINS:
            got = 0
            for i in np.flatnonzero((np.abs(b) >= b0) & (np.abs(b) < b1)):
                if got >= o.cand:
                    break
                v = unit(ra[i], dec[i])
                if (taken @ v[0]).max() > cmin:
                    continue
                taken = np.r_[taken, v]
                got += 1
                cands.append(dict(ra=round(ra[i], 3), dec=round(dec[i], 3), b=round(b[i], 2), l=round(l[i], 2),
                                  cell=f"b{b0}-{b1}_d{d0}-{d1}"))
    C = pd.DataFrame(cands)
    client = ApiClient()
    with ThreadPoolExecutor(4) as exe:
        res = list(exe.map(lambda r: useful_exposures(client, r.ra, r.dec), [r for _, r in C.iterrows()]))
    C["n_useful"], C["n_exp"] = zip(*res)
    C["name"] = [f"{o.prefix}_f{int(round(r.ra)):03d}{'p' if r.dec >= 0 else 'm'}{int(round(abs(r.dec))):02d}"
                 for _, r in C.iterrows()]
    C.to_csv(o.out.replace(".csv", "_all.csv"), index=False)
    select(C, o)


def select(C, o):
    C = C[C.n_exp >= MIN_EXP].sort_values("n_useful", ascending=False)
    S = C.groupby("cell").head(o.per_cell)
    S = pd.concat([S, C.drop(S.index).head(max(o.total - len(S), 0))])
    S = S.sort_values(["cell", "n_useful"], ascending=[True, False])
    S.to_csv(o.out, index=False)
    print(S.groupby("cell")[["n_useful", "n_exp"]].median().to_string())
    print(len(S), "fields selected")


if __name__ == "__main__":
    main()
