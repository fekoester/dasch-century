"""Leave-one-field-out memorisation test.

Model A was trained with field X in its training set; model B is the same recipe retrained with X held out.
Control fields C were held out of both. For every window (star, L, t0, kind) scored by both models:

    dS = S_B - S_A,   dD = |D_B| - |D_A|

Memorisation of real events in X predicts dS > 0, growing with S, on X but not on C (on C, dS is pure
retrain noise). Also reports span-window star maxima, field 99% thresholds and injection completeness.

Usage: python scripts/memo_test.py SDIR A_prefix B_prefix X_tag C_tag OUT_prefix [--inj INJ:TAG:FIELD ...]
  e.g. --inj f005p60_inj:f005p60:3 f330p30_inj:heldout:6  (threshold = q99 of span S_max of field FIELD in TAG)
  windows: SDIR/{A,B}_{X_tag}_windows.parquet and SDIR/{A,B}_{C_tag}_windows.parquet
  injections: SDIR/{A,B}_{inj}_stars.csv (or _windows.parquet) and SDIR/{inj}_truth.csv
"""
import argparse

import numpy as np
import pandas as pd

KEY = ["star", "L", "t0", "kind"]
BINS = [0, 1, 2, 5, 10, 20, 50, np.inf]


def paired(sdir, a, b, tag, span_only=True):
    wa = pd.read_parquet(f"{sdir}/{a}_{tag}_windows.parquet")
    wb = pd.read_parquet(f"{sdir}/{b}_{tag}_windows.parquet")
    if span_only:
        wa, wb = wa[wa.kind == "span"], wb[wb.kind == "span"]
    m = wa.merge(wb, on=KEY, suffixes=("_a", "_b"))
    m["dS"] = m.S_b - m.S_a
    m["dD"] = m.D_b.abs() - m.D_a.abs()
    m["Sm"] = np.maximum(m.S_a, m.S_b)
    return m


def by_bin(m):
    m = m.assign(bin=pd.cut(m.Sm, BINS, right=False))
    g = m.groupby("bin", observed=True)
    return pd.DataFrame({"n": g.size(), "dS_med": g.dS.median(), "dS_rel_med": g.apply(lambda x: (x.dS / x.Sm).median()),
                         "frac_B_higher": g.apply(lambda x: (x.dS > 0).mean()),
                         "dD_med": g.dD.median()}).round(3)


def star_max(m, col):
    i = m.groupby("star")[col].idxmax()
    return m.loc[i].set_index("star")


def main():
    ap = argparse.ArgumentParser()
    for k in ["sdir", "a", "b", "x", "c", "out"]:
        ap.add_argument(k)
    ap.add_argument("--inj", nargs="*", default=[])
    ap.add_argument("--star", default="")
    o = ap.parse_args()
    lines = []
    res = {}
    for name, tag in [("X (in A's training)", o.x), ("C (held out of both)", o.c)]:
        m = paired(o.sdir, o.a, o.b, tag)
        res[tag] = m
        t = by_bin(m)
        lines.append(f"== {name}: {tag}, {m.star.nunique()} stars, {len(m)} span windows")
        lines.append(t.to_string())
        sa, sb = star_max(m, "S_a"), star_max(m, "S_b")
        qa, qb = np.quantile(sa.S_a, 0.99), np.quantile(sb.S_b, 0.99)
        lines.append(f"star span-S_max q99: A {qa:.1f}  B {qb:.1f};  median A {sa.S_a.median():.2f}  B {sb.S_b.median():.2f}")
        top = pd.DataFrame({"S_a": sa.S_a, "S_b": sb.S_b}).assign(r_a=lambda d: d.S_a.rank(ascending=False),
                                                                 r_b=lambda d: d.S_b.rank(ascending=False))
        top["ratio"] = top.S_b / top.S_a
        tt = top.sort_values("S_b", ascending=False).head(15)
        lines.append("top-15 stars by B: median S_B/S_A = %.2f" % tt.ratio.median())
        lines.append(tt.round(2).to_string())
        if o.star:
            hit = top[top.index.str.contains(o.star)]
            if len(hit):
                lines.append(f"star {o.star}:\n{hit.round(2).to_string()}  (q99 A {qa:.1f}, B {qb:.1f})")
        res[tag + "_q"] = (qa, qb)
        res[tag + "_max"] = (sa, sb)
    for spec in o.inj:
        inj, tag, fidx = spec.split(":")
        sa, sb = res[tag + "_max"]
        sa, sb = sa[sa.field_a == int(fidx)], sb[sb.field_a == int(fidx)]
        qa, qb = np.quantile(sa.S_a, 0.99), np.quantile(sb.S_b, 0.99)
        tr = pd.read_csv(f"{o.sdir}/{inj}_truth.csv")
        tr["sid"] = tr.star.astype(str)
        core = tr.n_good_core if "n_good_core" in tr else tr.n_good_in
        out = {}
        for lab, p in [("A", o.a), ("B", o.b)]:
            w = pd.read_parquet(f"{o.sdir}/{p}_{inj}_windows.parquet")
            w = w[w.kind == "span"]
            sm = w.groupby("star").S.max()
            sm.index = sm.index.map(lambda s: s.split(":", 1)[1] if ":" in s else s)
            out[lab] = tr.sid.map(sm)
        dense = core >= 10
        da, db = out["A"] > qa, out["B"] > qb
        lines.append(f"== injections {inj}: field {fidx} q99 A {qa:.1f} B {qb:.1f}; dense n={dense.sum()}  "
                     f"completeness A {da[dense].mean():.2f}  B {db[dense].mean():.2f}  "
                     f"(A only {int((da & ~db)[dense].sum())}, B only {int((db & ~da)[dense].sum())}); "
                     f"median S_B/S_A {(out['B'] / out['A'])[dense].median():.3f}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{o.out}.txt", "w").write(txt + "\n")
    pd.concat([res[o.x].assign(set="X"), res[o.c].assign(set="C")]).to_parquet(f"{o.out}_pairs.parquet")


if __name__ == "__main__":
    main()
