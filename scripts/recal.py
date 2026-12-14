"""Per-field empirical-Bayes recalibration of learned-null search outputs (see mae_search.recal_table).

Usage: python scripts/recal.py <search_dir> <model_prefix> <out_prefix> [--fields f330p30=6 f110p35=7] [--tags ...]
Reads <search_dir>/<model_prefix>heldout_{windows,stars} (real held-out stars; field index per name) and, for each
field and tag, <search_dir>/<model_prefix><field>_<tag>_{windows,stars}. The calibration cells of a field are fitted
on that field's real stars only, because the shared-level variance g differs between fields. Writes the same files
with <out_prefix> in place of <model_prefix>; S becomes S_cal, the raw score is kept as S_raw.
"""
import argparse
import os

import pandas as pd

from dasch_century import mae_search as ms


def write(W, old, path):
    best = W.loc[W.groupby("star").S.idxmax()].rename(columns={"S": "S_max"}).reset_index(drop=True)
    o = old.set_index("star")
    best["log_s"], best["refmag"] = best.star.map(o.log_s).values, best.star.map(o.refmag).values
    best["flag"] = ms.flags(best)
    W.drop(columns=["cell"]).to_parquet(f"{path}_windows.parquet")
    best.drop(columns=["cell"]).to_csv(f"{path}_stars.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sdir")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--fields", nargs="+", default=["f330p30=6", "f110p35=7"])
    ap.add_argument("--tags", nargs="+", default=["inj", "asym", "ramp", "periodic"])
    o = ap.parse_args()
    fmap = dict((k, int(v)) for k, v in (s.split("=") for s in o.fields))
    pre = os.path.join(o.sdir, o.model)
    R = pd.read_parquet(f"{pre}heldout_windows.parquet")
    Rs = pd.read_csv(f"{pre}heldout_stars.csv")
    parts, tables = [], []
    for f, k in fmap.items():
        T = ms.recal_table(R[R.field == k])
        tables.append(T.assign(field=f))
        parts.append(ms.recalibrate(R[R.field == k], T))
        for tag in o.tags:
            p = f"{pre}{f}_{tag}"
            if not os.path.exists(f"{p}_windows.parquet"):
                print("missing", p)
                continue
            W = ms.recalibrate(pd.read_parquet(f"{p}_windows.parquet"), T)
            write(W, pd.read_csv(f"{p}_stars.csv"), os.path.join(o.sdir, f"{o.out}{f}_{tag}"))
            print(f, tag, {a: round(b, 4) for a, b in ms.calibration(W).items()})
    H = pd.concat(parts, ignore_index=True)
    write(H, Rs, os.path.join(o.sdir, f"{o.out}heldout"))
    pd.concat(tables).to_csv(os.path.join(o.sdir, f"{o.out}recal_table.csv"), index=False)
    for kind, g in H.groupby("kind"):
        print("held-out", kind, {a: round(b, 4) for a, b in ms.calibration(g).items()})


if __name__ == "__main__":
    main()
