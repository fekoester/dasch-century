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
    # detection also needs a top-5 rank in the field (only the top 5 per field are vetted): rank the injected
    # star's span S_max among the field's real stars' best clean S
    real = {fn: pd.read_csv(f"{out}/cand/{fn}_candidates.csv").S_clean.values for fn in inj.field.unique()}
    rank = [(real[f] > s_).sum() if np.isfinite(s_) else 10 ** 6 for f, s_ in zip(inj.field, inj.S)]
    inj["det"] = inj.det & (np.asarray(rank) < 5)
    # vetting (inject_vet.py): survives as "multi-series consistent", with the vetted window on the injected event
    V = pd.concat([pd.read_csv(f) for f in glob.glob(f"{out}/inj_vet/*.csv")])
    V = V[V.verdict.str.startswith("multi-series consistent") & (V.overlap > 0)]
    ok = set(V.field + "|" + V.star.astype(str))
    missing = set(inj.field) - set(pd.concat([pd.read_csv(f, usecols=["field"]) for f in
                                              glob.glob(f"{out}/inj_vet/*.csv")]).field)
    if missing:
        sys.exit(f"no inject_vet output for {sorted(missing)}")
    inj["surv"] = inj.det & (inj.field + "|" + inj.star.astype(str)).isin(ok)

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
         "+- is the binomial standard error of c_bar.  f95 = U_k / (N c_bar);  U_0 = 3.00",
         "det: S above q99 and top 5 in the field; vet: also 'multi-series consistent' on the injected window", ""]
    rows = []
    for dname, (lo, hi) in DUR.items():
        for dep in inj.depth.cat.categories:
            s = inj[(inj.depth == dep) & (inj.T_true > lo) & (inj.T_true <= hi)]
            k = int(((surv.depth == dep) & (surv["T"] >= lo) & (surv["T"] < hi)).sum())
            row = dict(dur=dname, depth=str(dep), k=k, n=len(s))
            for col, tag in (("det", ""), ("surv", "_vet")):
                g = s.groupby("band", observed=False)[col].agg(["mean", "size"])
                c = g["mean"].fillna(s[col].mean())
                cbar = float((Nb * c).sum() / N)
                se = float(np.sqrt(((Nb / N) ** 2 * c * (1 - c) / g["size"].clip(lower=1)).sum()))
                row.update({f"cbar{tag}": cbar, f"se{tag}": se, f"f95{tag}": U(k) / (N * cbar)})
                row.update({f"c{tag}|b|{b}": round(m, 2) for b, m in g["mean"].items()})
            rows.append(row)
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
        inj.drop(columns=["depth"]).to_csv(os.path.join(os.path.dirname(dest), "injections_all.csv.gz"), index=False)
        paper_tables(R, N, len(surv), os.path.join(os.path.dirname(os.path.abspath(dest)), "..", "paper"))


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def paper_tables(R, N, nsurv, pdir):
    """paper/tab_limits.tex and paper/numbers.tex from the limit table."""
    os.makedirs(pdir, exist_ok=True)
    lab = {"(0.1, 0.2]": "0.10--0.20", "(0.2, 0.35]": "0.20--0.35", "(0.35, 0.6]": "0.35--0.60",
           "(0.6, 1.0]": "0.60--1.00", "(1.0, 1.5]": "1.00--1.50"}
    lines = [r"\begin{deluxetable*}{llccccc}",
             r"\tablecaption{95\% upper limits on the fraction $f$ of stars with an unexplained event during 1885--1990"
             f" ($N={N:,}$".replace(",", "{,}") + r" stars). $\bar c$: star-weighted completeness (detection and"
             r" vetting) with its binomial standard error; $k$: unexplained survivors in the bin, counted as events;"
             r" last column: ratio of the limit with and without vetting losses.\label{tab:limits}}",
             r"\tablehead{\colhead{duration} & \colhead{depth [mag]} & \colhead{$\bar c$} & \colhead{$k$} &"
             r" \colhead{$f_{95}$} & \colhead{$f_{95}$ (detection only)} & \colhead{ratio}}",
             r"\startdata"]
    for _, r in R.iterrows():
        lines.append(f"{r.dur.replace('-', '--')} & {lab[r.depth]} & ${r.cbar_vet:.2f}\\pm{r.se_vet:.2f}$ & {r.k} & "
                     f"${sci(r.f95_vet)}$ & ${sci(r.f95)}$ & {r.f95_vet / r.f95:.1f}\\\\")
    lines += [r"\enddata", r"\end{deluxetable*}"]
    open(f"{pdir}/tab_limits.tex", "w").write("\n".join(lines) + "\n")
    get = lambda dur, dep: R[(R.dur == dur) & (R.depth == dep)].iloc[0]
    deep, mid = get("2-20 yr", "(0.6, 1.0]"), get("2-20 yr", "(0.35, 0.6]")
    nums = {"flimLongDeep": sci(deep.f95_vet), "flimLongMid": sci(mid.f95_vet),
            "oneinLongMid": f"1 in {int(round(1 / mid.f95_vet, -2)):,}",
            "cvetLongDeep": f"{deep.cbar_vet:.2f}", "cdetLongDeep": f"{deep.cbar:.2f}", "nsurv": str(nsurv)}
    open(f"{pdir}/numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
