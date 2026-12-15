"""Resumable phase-1 driver: per field pull -> prep -> hierarchical fit -> MAE arrays -> search.

Each stage writes a marker out/p1/<name>.<stage>.done; a re-run skips finished stages, so the driver can be
restarted after a container restart. A stage waits for the previous stage's marker, so several drivers can run
side by side as a pipeline (e.g. --stages pull,prep | fit,mae | search); 'search' also waits for the params.
A stage is claimed with an O_EXCL '.running' file, so two drivers on the same stage (one with --reverse) split the list.

Usage: python scripts/archive_run.py <fields.csv> <params.pkl> [--stages pull,prep,fit,mae,search]
       [--max-stars 600] [--only name,...]
Run from the scratch root (data/, out/hm/, out/search/, out/p1/ live there).
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

RADIUS, MAGLIM = 2700, 14.0
ORDER = ["pull", "prep", "fit", "mae", "search"]


def run(cmd, log):
    t = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fields"); ap.add_argument("params")
    ap.add_argument("--stages", default="pull,prep,fit,mae,search")
    ap.add_argument("--max-stars", type=int, default=600)
    ap.add_argument("--only", default="")
    ap.add_argument("--reverse", action="store_true", help="walk the field list backwards")
    o = ap.parse_args()
    F = pd.read_csv(o.fields)
    if o.only:
        F = F[F.name.isin(o.only.split(","))]
    if o.reverse:
        F = F.iloc[::-1]
    os.makedirs("out/p1", exist_ok=True)
    py = sys.executable
    for _, r in F.iterrows():
        n = r["name"]
        log = f"out/p1/{n}.log"
        cmds = {
            "pull": [py, "-m", "dasch_century.pull", str(r.ra), str(r.dec), str(RADIUS), str(MAGLIM), f"data/{n}",
                     str(o.max_stars)],
            "prep": [py, "-m", "dasch_century.prep", f"data/{n}", f"data/{n}.parquet"],
            "fit": [py, "-m", "dasch_century.hiermodel", f"data/{n}.parquet", f"out/hm/{n}"],
            "mae": [py, "-m", "dasch_century.mae", "build", f"data/{n}.parquet", f"out/hm/{n}"],
            "search": [py, "-m", "dasch_century.mae_search", "search", o.params, f"out/search/p1_{n}",
                       f"out/hm/{n}_mae.npz", "--noleak", "--ends"],
        }
        for st in o.stages.split(","):
            mk = f"out/p1/{n}.{st}.done"
            if os.path.exists(mk):
                continue
            prev = ORDER[ORDER.index(st) - 1] if ORDER.index(st) else None
            while (prev and not os.path.exists(f"out/p1/{n}.{prev}.done")) or \
                    (st == "search" and not os.path.exists(o.params)):
                if prev and os.path.exists(f"out/p1/{n}.{prev}.failed"):
                    break
                time.sleep(30)
            if prev and not os.path.exists(f"out/p1/{n}.{prev}.done"):
                break
            claim = f"out/p1/{n}.{st}.running"  # atomic claim: several drivers may share one stage
            try:
                os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                break
            rc, dt = run(cmds[st], log)
            os.remove(claim)
            print(f"{time.strftime('%H:%M:%S')} {n} {st} rc={rc} {dt / 60:.1f} min", flush=True)
            if rc != 0:
                open(f"out/p1/{n}.{st}.failed", "w").write(f"{rc}\n")
                break
            open(mk, "w").write(f"{dt:.0f}\n")


if __name__ == "__main__":
    main()
