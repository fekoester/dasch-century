"""Vetting completeness: run the full series_check cascade on the injected events.

The detection completeness (p1_inject.py score) counts an injection as found when its span S_max exceeds the
field's q99. A real event must also survive vetting and end as "multi-series consistent" to be counted. This
script re-creates each injection field's injected table exactly (same seed and star list as p1_inject.py run),
refits the star parameters as the search did, takes each detected injection's best span window from the
injected search, runs every series_check test on it, and applies verdict().

usage (from the scratch root): PYTHONPATH=scripts python scripts/inject_vet.py <pre> <field>...
writes out/inj_vet/<field>.csv; check that the re-created truth matches out/search/<field>_inj_truth.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

import series_check as sc
from dasch_century import events as ev
from dasch_century import hiermodel as hm


def span_best(path):
    w = pd.read_parquet(path, columns=["star", "kind", "t0", "t1", "D", "S"])
    w = w[w.kind == "span"]
    b = w.loc[w.groupby("star").S.idxmax()]
    b.index = b.star.map(lambda x: x.split(":", 1)[1])
    return b


def run_field(pre, n):
    F = pd.read_csv(f"out/{pre}_inj_fields.csv").set_index("name")
    k = min(120, int(F.loc[n, "nstar"]) // 2)
    df, d, meta, p = ev.load_fit(f"out/hm/{n}", f"data/{n}.parquet")
    rng = np.random.default_rng(1)
    stars = rng.choice(meta["stars"], size=min(k, meta["N"]), replace=False)
    dfi, truth = ev.inject(df, stars, rng, depth_range=(0.1, 1.5), dur_range=(0.5, 20.0), log_uniform=True,
                           shape="box", **ev.selection(p))
    saved = pd.read_csv(f"out/search/{n}_inj_truth.csv")
    same = len(saved) == len(truth) and np.allclose(saved.D_true.values, truth.D_true.values) \
        and (saved.star.astype(str).values == truth.star.astype(str).values).all()
    if not same:
        sys.exit(f"{n}: re-created injections differ from the saved truth")
    di, mi = hm.build_data(dfi)
    p2 = hm.fit(p, di, mi["scale"], iters=400, only=ev.STAR_KEYS, verbose=False)
    mu0, _ = (np.asarray(x) for x in hm.mu_sigma(p2, di))
    dfr = dfi.assign(mu0=mu0, r=dfi.m - mu0)

    inj = pd.read_csv(f"out/{pre}_inj_injections.csv")
    inj = inj[(inj.field == n) & inj.det].copy()
    best = span_best(f"out/search/p1inj_{n}_windows.parquet")
    rows = []
    for _, t in inj.iterrows():
        sid = str(t.star)
        if sid not in best.index:
            continue
        w = best.loc[sid]
        summ, R = sc.check(dfr, sid, w.t0, w.t1)
        summ.update(sc.detfrac(dfr, sid, w.t0, w.t1))
        summ.update(sc.neighbours(dfr, sid, w.t0, w.t1))
        summ.update(sc.bimodal(dfr, sid, w.t0, w.t1, w.D))
        summ.update(sc.peers(dfr, sid, w.t0, w.t1, summ.get("shift_wmean", np.nan)))
        summ.update(sc.blend_risk(dfr, sid, R, sc.series_psf("data", n, sid)))
        c = pd.Series(dict(D=w.D, **summ))
        overlap = max(0.0, min(w.t1, t.t1_true) - max(w.t0, t.t0_true))
        rows.append(dict(field=n, star=sid, D_true=t.D_true, T_true=t.T_true, t0_true=t.t0_true,
                         n_good_in=t.n_good_in, absb=t.absb, S=t.S, q99=t.q99, t0=w.t0, t1=w.t1, D=w.D,
                         overlap=overlap, verdict=sc.verdict(c), **summ))
        print(f"{n} {sid} D_true={t.D_true:.2f} T={t.T_true:.1f} -> {rows[-1]['verdict']}", flush=True)
    os.makedirs("out/inj_vet", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"out/inj_vet/{n}.csv", index=False)


if __name__ == "__main__":
    pre = sys.argv[1]
    for n in sys.argv[2:]:
        if os.path.exists(f"out/inj_vet/{n}.csv"):
            continue
        run_field(pre, n)
