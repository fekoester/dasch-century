"""Occurrence-rate upper limits from the phase-1 + phase-2a search, using the injection completeness.

Completeness c is measured per |b| band, then weighted by how many stars were searched in that band:
    expected detections  mu(f) = f * sum_b N_b c_b,
so the 95% limit for k observed events is f < U_k / sum_b N_b c_b, where U_k is the one-sided 95% Poisson
upper limit (U_0 = 3.00). c is taken over ALL injections: a star with no plates in the window counts as a miss,
so c folds in temporal coverage.

Unexplained events: survivors of the vetting cascade ("multi-series consistent", excess >= 1, no Gaia
variability class), counted in the same depth x duration bins as the injections.

usage: python scripts/rate_limit.py <scratch out dir> [results/limits.txt]
"""
import sys
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2

BANDS = [0, 5, 15, 40, 90]
DEPTH = [0.1, 0.2, 0.35, 0.6, 1.0, 1.5]
DUR = {"0.5-2 yr": (0.5, 2), "2-20 yr": (2, 20.001)}  # survivors: lo <= T < hi (window lengths are discrete)


def U(k, cl=0.95):
    return 0.5 * chi2.ppf(cl, 2 * (k + 1))


def band(absb):
    return pd.cut(absb, BANDS, right=False, labels=[f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])])


def main(out, dest=None):
    inj = pd.concat([pd.read_csv(f"{out}/{p}_inj_injections.csv").assign(phase=p) for p in ("p1", "p2")],
                    ignore_index=True)
    inj = inj[inj.T_true >= 0.5]
    inj["band"] = band(inj.absb)
    inj["depth"] = pd.cut(inj.D_true.abs(), DEPTH)

    # stars searched per band (one row per searched star in the per-field candidate tables)
    fld = pd.concat([pd.read_csv(f"{out}/{p}_fields.csv") for p in ("p1", "p2")]).set_index("name")
    nst = {}
    for f in glob.glob(f"{out}/cand/p[12]_f*_candidates.csv"):
        n = os.path.basename(f)[:-len("_candidates.csv")]
        nst[n] = sum(1 for _ in open(f)) - 1
    st = pd.DataFrame({"n": pd.Series(nst)}).join(fld[["b"]])
    st["band"] = band(st.b.abs())
    Nb = st.groupby("band", observed=False).n.sum()
    N = int(Nb.sum())

    # unexplained survivors
    vet = pd.concat([pd.read_csv(f) for f in ("results/p1/p1_all_vet.csv", "results/p2/p2_all_vet.csv")])
    vet = vet.drop_duplicates(["star", "fname", "t0", "t1"])
    surv = vet[vet.verdict.str.startswith("multi-series consistent") & (vet.excess >= 1) & vet.known_class.isna()]
    surv = surv.assign(depth=pd.cut(surv.D.abs(), DEPTH), T=surv.t1 - surv.t0)

    L = [f"N = {N} searched stars ({len(st)} fields); per |b| band: " +
         ", ".join(f"{k}: {v}" for k, v in Nb.items()),
         f"injections: {len(inj)} (p1 {sum(inj.phase == 'p1')}, p2 {sum(inj.phase == 'p2')}); "
         f"unexplained survivors: {len(surv)} (|D| {surv.D.abs().min():.2f}-{surv.D.abs().max():.2f} mag)",
         "",
         "completeness c (all injections; n in brackets) by |b| band, then star-weighted c_bar = sum N_b c_b / N",
         "+- is the binomial standard error of c_bar.  f95 = U_k / (N c_bar);  U_0 = 3.00", ""]
    rows = []
    for dname, (lo, hi) in DUR.items():
        for dep in inj.depth.cat.categories:
            s = inj[(inj.depth == dep) & (inj.T_true > lo) & (inj.T_true <= hi)]
            g = s.groupby("band", observed=False).det.agg(["mean", "size"])
            c = g["mean"].fillna(s.det.mean())
            cbar = float((Nb * c).sum() / N)
            se = float(np.sqrt(((Nb / N) ** 2 * c * (1 - c) / g["size"].clip(lower=1)).sum()))
            k = int(((surv.depth == dep) & (surv["T"] >= lo) & (surv["T"] < hi)).sum())
            f95 = U(k) / (N * cbar)
            rows.append(dict(dur=dname, depth=str(dep), cbar=cbar, se=se, k=k, f95=f95,
                             c_pooled=s.det.mean(), **{f"c|b|{b}": f"{m:.2f} ({n})" for b, (m, n) in g.iterrows()}))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    L.append(R.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    L += ["", "k = unexplained survivors in the bin (treated as real: conservative). Head/tail windows longer than 20 yr are\n"
          "outside the injected range and not counted. Survivors:",
          surv[["fname", "star", "t0", "t1", "D", "excess", "n_families_2sig"]]
          .sort_values("D", key=abs, ascending=False).to_string(index=False, float_format=lambda x: f"{x:.2f}")]
    txt = "\n".join(L)
    print(txt)
    if dest:
        open(dest, "w").write(txt + "\n")
        R.to_csv(dest.replace(".txt", ".csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
