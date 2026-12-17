"""Phase 1 injection completeness on new fields, scored by the same learned null as the search.

select: one field per (|b|, Dec) cell (the median-star-count field of the cell) -> out/p1_inj_fields.csv
run:    per field (claim-locked, so several lanes can run side by side):
          mae_search inject data/<n>.parquet out/hm/<n> out/search/<n>_inj --n min(120, N/2)
          mae_search search <params> out/search/p1inj_<n> out/search/<n>_inj_mae.npz --noleak --ends
score:  completeness = P(span S_max of an injected star > the clean field's q99 of span S_max), for injections
        with >= 10 good rows inside, by depth and duration bins; also per field and per |b| band.

Usage: python scripts/p1_inject.py select [prefix=p1] [per_cell=1] | run <params.pkl> [prefix] | score <out> [prefix]
(prefix p2: phase-2 fields, out/p2_fields.csv -> out/p2_inj_fields.csv; per_cell 2 adds the field nearest the
cell's upper star-count quartile.)
Run from the scratch root.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd


def nstars(n):
    return sum(1 for _ in open(f"out/hm/{n}_stars.csv")) - 1


def select(pre="p1", per_cell=1):
    F = pd.read_csv(f"out/{pre}_fields.csv")
    F["nstar"] = [nstars(n) for n in F.name]
    pick = []
    for _, g in F.groupby("cell"):
        for q in [0.5, 0.75][:per_cell]:
            pick.append(g.iloc[(g.nstar - g.nstar.quantile(q)).abs().argsort().iloc[0]])
    S = pd.DataFrame(pick).drop_duplicates("name")
    S.to_csv(f"out/{pre}_inj_fields.csv", index=False)
    print(S[["name", "cell", "b", "nstar"]].to_string(index=False))


def run(params, pre="p1"):
    S = pd.read_csv(f"out/{pre}_inj_fields.csv")
    py = sys.executable
    for _, r in S.iterrows():
        n = r["name"]
        if os.path.exists(f"out/p1/{n}.inj.done"):
            continue
        claim = f"out/p1/{n}.inj.running"
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        log = open(f"out/p1/{n}.inj.log", "a")
        t = time.time()
        k = str(min(120, int(r.nstar) // 2))
        steps = [[py, "-m", "dasch_century.mae_search", "inject", f"data/{n}.parquet", f"out/hm/{n}",
                  f"out/search/{n}_inj", "--n", k, "--seed", "1"],
                 [py, "-m", "dasch_century.mae_search", "search", params, f"out/search/p1inj_{n}",
                  f"out/search/{n}_inj_mae.npz", "--noleak", "--ends"]]
        rc = 0
        for c in steps:
            if c[3] == "search" and os.path.exists(f"out/search/p1inj_{n}_windows.parquet"):
                continue
            log.write(f"\n$ {' '.join(c)}\n"); log.flush()
            rc = subprocess.run(c, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                break
        os.remove(claim)
        open(f"out/p1/{n}.inj.{'done' if rc == 0 else 'failed'}", "w").write(f"{time.time() - t:.0f}\n")
        print(f"{time.strftime('%H:%M:%S')} {n} inj rc={rc} {(time.time() - t) / 60:.1f} min", flush=True)


def span_max(path):
    w = pd.read_parquet(path, columns=["star", "kind", "S"])
    s = w[w.kind == "span"].groupby("star").S.max()
    s.index = s.index.map(lambda x: x.split(":", 1)[1])
    return s


def score(out, pre="p1"):
    S = pd.read_csv(f"out/{pre}_inj_fields.csv")
    rows = []
    for _, r in S.iterrows():
        n = r["name"]
        if not os.path.exists(f"out/p1/{n}.inj.done"):
            continue
        q99 = span_max(f"out/search/p1_{n}_windows.parquet").quantile(0.99)
        sm = span_max(f"out/search/p1inj_{n}_windows.parquet")
        tr = pd.read_csv(f"out/search/{n}_inj_truth.csv")
        tr["S"] = tr.star.astype(str).map(sm)
        tr["det"] = tr.S > q99
        rows.append(tr.assign(field=n, cell=r.cell, absb=abs(r.b), q99=q99))
    A = pd.concat(rows, ignore_index=True)
    A.to_csv(f"{out}_injections.csv", index=False)
    d = A[A.n_good_in >= 10].copy()
    d["depth"] = pd.cut(d.D_true.abs(), [0.1, 0.2, 0.35, 0.6, 1.0, 1.5])
    d["dur"] = pd.cut(d.T_true, [0.5, 1, 2, 5, 10, 20])
    lines = [f"fields scored: {A.field.nunique()}; injections {len(A)}, with >= 10 good rows inside {len(d)}",
             f"overall completeness (S_span > field q99): {d.det.mean():.3f}",
             "\nby depth [mag]:", d.groupby("depth", observed=True).det.agg(["mean", "size"]).round(3).to_string(),
             "\nby duration [yr]:", d.groupby("dur", observed=True).det.agg(["mean", "size"]).round(3).to_string(),
             "\ndepth x duration:", d.pivot_table(index="depth", columns="dur", values="det", aggfunc="mean",
                                                  observed=True).round(2).to_string(),
             "\nper field:", d.groupby(["field", "cell"]).agg(q99=("q99", "first"), comp=("det", "mean"),
                                                             n=("det", "size")).round(3).to_string()]
    txt = "\n".join(lines)
    print(txt)
    open(f"{out}.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(*(sys.argv[2:3] or ["p1"]), *[int(x) for x in sys.argv[3:4]])
    elif cmd == "run":
        run(sys.argv[2], *sys.argv[3:4])
    else:
        score(sys.argv[2], *sys.argv[3:4])
