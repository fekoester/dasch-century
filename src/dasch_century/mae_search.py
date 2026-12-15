"""Anomaly search with the MAE as a learned null.

For a star and a window W of L half-year bins, hide W, let the MAE predict the hidden bins' offsets
(o_b, u_b, w_b) from the rest of the light curve, and fit one free shift D on top:

    l_W(D) = sum_{b in W} log Int N(x; o_b + D, u_b^2) prod_{r in b} p(row_r | mu0_r + x, var0_r + w_b^2) dx
    S_W    = max_D l_W(D) - l_W(0)

This is the joint fit's likelihood-ratio test (joint.py) with the parametric null replaced by the learned
one, which knows the star's own variability. For a fixed window, 2 S_W ~ chi2_1 if the learned predictive
is calibrated. The star statistic is S_max = max_W S_W, calibrated empirically on a field's stars.

Windows: L in LENGTHS bins (0.5-20 yr, the span range seen in training), stride L/2. Integrals by
Gauss-Hermite as in training; D on a coarse grid [-3, 5] mag, then a fine grid around the maximum.

Usage:
  python -m dasch_century.mae_search search <params.pkl> <out_prefix> <field_mae.npz>... [--fields i,j]
      -> <out_prefix>_windows.parquet (every window), <out_prefix>_stars.csv (best window per star)
  python -m dasch_century.mae_search inject <table> <fit_prefix> <out_prefix> [--n 100] [--seed 0]
      [--shape box|ramp|asym|periodic]
      -> injected copy of a fitted field (log-uniform depth 0.1-1.5 mag, duration/period 0.5-20 yr):
         <out>_truth.csv, <out>_mae.npz (star parameters refitted, as in joint.main), <out>_joint.csv
"""
import argparse
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import events as ev
from . import hiermodel as hm
from . import joint
from . import mae

NB, BIN, T_LO = mae.NB, mae.BIN, mae.T_LO
LENGTHS = (1, 2, 4, 8, 16, 32, 40)
D_COARSE = np.linspace(-3.0, 5.0, 41).astype(np.float32)   # 0.2 mag; index 15 is D = 0
I0 = 15
D_FINE = np.linspace(-0.2, 0.2, 21).astype(np.float32)     # 0.02 mag around the coarse maximum
SLOTS = 1 << 15                                            # window x row slots per scoring call
WMAX = 64                                                  # windows per scoring call (per-bin sums: W x NB)
WPRED = 64                                                 # windows per transformer call
ROWK = ("mu0", "var0", "eta", "m", "e", "good", "ctl", "lim")


def stride(L):
    return max(1, L // 2)


END_STEP = 4                                               # head / tail windows every 2 yr


def windows(bins, ends=False):
    """(L, start_bin, r0, r1, kind) for every window with at least one row; bins sorted per row.
    kind 0: spans of LENGTHS bins. ends=True adds kind 1 (tail: hide everything from a bin on, i.e. forecast
    from the past) and kind 2 (head: hide everything before a bin): one-sided windows for persistent changes."""
    out = []
    for L in LENGTHS:
        for s in range(0, NB - L + 1, stride(L)):
            out.append((L, s, 0))
    if ends:
        for s in range(END_STEP, NB - END_STEP + 1, END_STEP):
            out.append((NB - s, s, 1))
            out.append((s, 0, 2))
    w = []
    for L, s, k in out:
        r0, r1 = np.searchsorted(bins, s), np.searchsorted(bins, s + L)
        if r1 > r0:
            w.append((L, s, r0, r1, k))
    return np.array(w, dtype=np.int64)


@jax.jit
def _tokens(params, bt):
    return mae.bin_tokens(params, bt, jnp.zeros(bt["valid"].shape[:1] + (NB,), bool))


@jax.jit
def _predict(params, tok, cls, masks):
    W = masks.shape[0]
    zb, zc = mae.transformer(params, jnp.broadcast_to(tok, (W,) + tok.shape[1:]),
                             jnp.broadcast_to(cls, (W,) + cls.shape[1:]), masks)
    g = mae.shared_sd(params, zc) if "g_head" in params else jnp.zeros(W)
    return (*mae.heads(params, zb), g)


@partial(jax.jit, static_argnames="W")
def _score(rows, valid, ob, ub, wb, seg, Dg, glob, W):
    """l_W(D) - l_W(D_ref) per window, with D_ref the last column of Dg.
    rows: dict of (W, R) row arrays, padded with copies of real rows; valid (W, R); ob/ub/wb (W, R) per-row
    predictions; seg (W, R) = window slot * NB + bin; Dg (W, nD)."""
    shift = (ob[..., None, None] + np.sqrt(2.0) * ub[..., None, None] * mae.GH_Z[:, None]
             + Dg[:, None, None, :])                                                  # (W, R, K, nD)
    x = {k: rows[k][..., None, None] for k in ROWK}
    ll = hm.row_terms(x["mu0"] + shift, x["var0"] + wb[..., None, None] ** 2, x["eta"], x["m"], x["e"],
                      x["good"], x["ctl"], x["lim"], glob[0], glob[1], glob[2])
    ll = jnp.where(valid[..., None, None], ll, 0.0)        # padding must not reach the sum (0 * -inf = nan)
    K, nD = ll.shape[-2:]
    Lk = jax.ops.segment_sum(ll.reshape(-1, K, nD), seg.reshape(-1), num_segments=W * NB).reshape(W, NB, K, nD)
    lp = jax.scipy.special.logsumexp(Lk + jnp.log(mae.GH_W / np.sqrt(np.pi))[:, None], axis=2)  # empty bin: 0
    return (lp - lp[..., -1:]).sum(1)                                                 # (W, nD)


def _bucket(n):
    return 1 << max(4, int(np.ceil(np.log2(max(n, 1)))))


def search_star(params, data, i, ends=False):
    """All windows of star i: L, t0, t1, kind, n_rows, n_good, S, D, sD."""
    bt = {k: jnp.asarray(v) for k, v in data.batch([i]).items()}
    tok, cls = _tokens(params, bt)
    sl = slice(data.start[i], data.start[i] + data.n[i])
    bins = data.bin_of_row[sl]
    rows = {k: data.rows["r_" + k][sl] for k in ROWK}
    glob = jnp.asarray(data.glob[i], jnp.float32)
    win = windows(bins, ends)
    # head/tail windows hiding more of the star's rows than the training masks did (MAX_FRAC) are out of range
    win = win[(win[:, 4] == 0) | ((win[:, 3] - win[:, 2]) <= MAX_FRAC * len(bins))]
    nw = len(win)
    masks = np.zeros((nw, NB), bool)
    for k, (L, s, _, _, _) in enumerate(win):
        masks[k, s:s + L] = True
    O, U, Wd = (np.zeros((nw, NB), np.float32) for _ in range(3))
    G = np.zeros(nw, np.float32)
    for c in range(0, nw, WPRED):
        mk = np.zeros((WPRED, NB), bool)
        mk[:min(WPRED, nw - c)] = masks[c:c + WPRED]
        o, u, w, g = (np.asarray(v) for v in _predict(params, tok, cls, jnp.asarray(mk)))
        n_ = min(WPRED, nw - c)
        O[c:c + n_], U[c:c + n_], Wd[c:c + n_], G[c:c + n_] = o[:n_], u[:n_], w[:n_], g[:n_]

    S, D, sD = np.zeros(nw), np.zeros(nw), np.zeros(nw)
    nrow = win[:, 3] - win[:, 2]
    buck = np.array([_bucket(n) for n in nrow])
    for R in np.unique(buck):
        ks = np.flatnonzero(buck == R)
        Wc = int(min(WMAX, max(1, SLOTS // R)))
        for c in range(0, len(ks), Wc):
            kk = ks[c:c + Wc]
            n_ = len(kk)
            kp = np.concatenate([kk, np.repeat(kk[-1:], Wc - n_)])                    # pad by repetition
            idx = win[kp, 2][:, None] + np.arange(R)[None]
            valid = idx < win[kp, 3][:, None]
            idx = np.minimum(idx, win[kp, 3][:, None] - 1)                            # pad with real rows
            g = {k: jnp.asarray(v[idx].astype(np.float32 if v.dtype != bool else bool)) for k, v in rows.items()}
            vj = jnp.asarray(valid)
            rb = bins[idx]
            seg = jnp.asarray((np.arange(Wc)[:, None] * NB + rb).astype(np.int32))
            pick = lambda A: jnp.asarray(A[kp[:, None], rb])
            ob, ub, wb = pick(O), pick(U), pick(Wd)
            coarse = np.asarray(_score(g, vj, ob, ub, wb, seg, jnp.asarray(np.tile(D_COARSE, (Wc, 1))), glob, Wc))
            coarse = coarse - coarse[:, I0:I0 + 1]
            Dc = D_COARSE[np.argmax(coarse, 1)]
            Dg = np.concatenate([Dc[:, None] + D_FINE[None], np.zeros((Wc, 1), np.float32)], 1)
            fine = np.asarray(_score(g, vj, ob, ub, wb, seg, jnp.asarray(Dg), glob, Wc))[:, :-1]
            j = np.clip(np.argmax(fine, 1), 1, len(D_FINE) - 2)
            r = np.arange(Wc)
            f0, f1, f2 = fine[r, j - 1], fine[r, j], fine[r, j + 1]
            h = D_FINE[1] - D_FINE[0]
            curv = (f0 - 2 * f1 + f2) / h ** 2
            off = np.where(curv < 0, 0.5 * h * (f0 - f2) / np.where(curv < 0, f0 - 2 * f1 + f2, 1), 0.0)
            off = np.clip(off, -h, h)
            Dh = Dg[r, j] + off
            # parabola value at the clipped offset (the closed-form peak diverges where l(D) is flat, e.g. at
            # large D once the star is below every plate limit)
            Sm = np.maximum(f1 + off * (f2 - f0) / (2 * h) + 0.5 * np.minimum(curv, 0) * off ** 2, f1)
            S[kk], D[kk] = np.maximum(Sm, 0)[:n_], Dh[:n_]
            sD[kk] = np.where(curv < 0, 1 / np.sqrt(np.maximum(-curv, 1e-12)), np.nan)[:n_]
    cg = np.concatenate([[0], np.cumsum(rows["good"])])
    good = cg[win[:, 3]] - cg[win[:, 2]]
    out = dict(L=win[:, 0], t0=T_LO + BIN * win[:, 1], t1=T_LO + BIN * (win[:, 1] + win[:, 0]),
               kind=np.array(["span", "tail", "head"])[win[:, 4]],
               n_rows=win[:, 3] - win[:, 2], n_good=good, S=S, D=D, sD=sD)
    if "g_head" in params:
        # shared-offset model: the null integrates the common offset eps ~ N(0, g^2) of the hidden bins, so the
        # likelihood ratio for D is the Laplace form D^2 / 2 (sD^2 + g^2) (bounded by the factorised S)
        q = D ** 2 / (2 * (np.nan_to_num(sD, nan=0.0) ** 2 + G.astype(float) ** 2))
        out.update(S=np.minimum(S, q), S_raw=S, g=G)
    return pd.DataFrame(out)


def search(params, data, idx, out_prefix=None, verbose=True, ends=False):
    t0, parts = time.time(), []
    for c, i in enumerate(idx):
        w = search_star(params, data, i, ends)
        w.insert(0, "star", data.names[i])
        w.insert(1, "field", data.field[i])
        parts.append(w)
        if verbose and ((c + 1) % 25 == 0 or c + 1 == len(idx)):
            print(f"  searched {c + 1}/{len(idx)} stars  {time.time() - t0:.0f}s", flush=True)
    W = pd.concat(parts, ignore_index=True)
    best = W.loc[W.groupby("star").S.idxmax()].rename(columns={"S": "S_max"}).reset_index(drop=True)
    j = [list(data.names).index(s) for s in best.star]
    best["log_s"] = data.star["s_log_s"][j]
    best["refmag"] = data.star["s_refmag"][j]
    best["flag"] = flags(best)
    if out_prefix:
        W.to_parquet(f"{out_prefix}_windows.parquet", index=False)
        best.to_csv(f"{out_prefix}_stars.csv", index=False)
    return W, best


def flags(b):
    """Quality flags for a best window: 'vanish' (D at the grid edge: below every plate limit, a lower limit),
    'nodet' (no good detection in the window: the evidence is non-detections only), 'few' (one or two
    detections carry it: plate defects, false matches, single-epoch outliers), 'bright' (refmag < 9:
    saturation / deblending losses in the DASCH photometry), 'late' (window inside 1970-1990, the sparse
    late plate series)."""
    f = np.where(b.D >= D_COARSE[-1], "vanish,", "")
    f = np.char.add(f, np.where(b.n_good == 0, "nodet,", np.where(b.n_good <= 2, "few,", "")))
    f = np.char.add(f, np.where(b.refmag < 9.0, "bright,", ""))
    f = np.char.add(f, np.where(b.t0 >= 1970.0, "late,", ""))
    return pd.Series(f, index=b.index).str.rstrip(",")


def coherence(W, q=0.01, p_veto=1e-4):
    """Field-coherent windows: (field, L, t0) where improbably many stars have a q-level hit (2S > chi2_1
    quantile) with the same sign of D, against the field's base rate per sign. Unrelated stars cannot dim or
    brighten in sync, so these are plate systematics (zero points, limits, plate series).
    Returns one row per window with counts, binomial tail p and `veto`."""
    from scipy.stats import binom, chi2
    hit = 2 * W.S.values > chi2.isf(q, 1)
    X = W.assign(dim=hit & (W.D.values > 0), bri=hit & (W.D.values < 0))
    out = []
    for f, g in X.groupby("field"):
        c = g.groupby(["L", "t0", "t1"]).agg(n=("S", "size"), n_dim=("dim", "sum"), n_bri=("bri", "sum")).reset_index()
        for k in ("dim", "bri"):
            c[f"p_{k}"] = binom.sf(c[f"n_{k}"] - 1, c.n, g[k].mean())
        c["field"] = f
        out.append(c)
    C = pd.concat(out, ignore_index=True)
    C["veto_dim"], C["veto_bri"] = C.p_dim < p_veto, C.p_bri < p_veto
    return C


def apply_veto(W, C, frac=0.5, scale=None):
    """Mark windows covered (>= frac of their length) by a vetoed window of the same field and sign.
    scale: if set, a vetoed window only vetoes windows at least 1/scale of its own length; coherence is
    scale-specific, and a field-wide long-term drift (e.g. a vetoed 1945-1990 tail) must not swallow every short
    window inside it."""
    v = np.zeros(len(W), bool)
    for (f, sgn), col in (((None, 1), "veto_dim"), ((None, -1), "veto_bri")):
        V = C[C[col]]
        for fld, g in V.groupby("field"):
            m = (W.field.values == fld) & (np.sign(W.D.values) == sgn)
            if not m.any():
                continue
            a0, a1 = W.t0.values[m], W.t1.values[m]
            ov = np.zeros(m.sum())
            for b0, b1 in zip(g.t0.values, g.t1.values):
                o_ = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)
                if scale:
                    o_ = np.where(scale * (a1 - a0) >= b1 - b0, o_, 0)
                ov = np.maximum(ov, o_)
            v[np.flatnonzero(m)[ov >= frac * (a1 - a0)]] = True
    return v


def calibration(W):
    """Fraction of windows above chi2_1 quantiles of 2S: ~0.05 / 0.01 / 0.001 if the learned null is
    calibrated and anomalies are rare."""
    from scipy.stats import chi2
    t = 2 * W.S.values
    return {f"P(2S>{q:.2f})": float(np.mean(t > q)) for q in chi2.isf([0.05, 0.01, 0.001], 1)}


MAX_FRAC = 0.6      # head/tail windows hiding more of the star's rows than the training masks did are dropped
FRAC_BINS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
CHI2_1_MEDIAN = 0.45494


def _recal_keys(W):
    """Calibration cell of each window: span windows by length L; head/tail windows by kind and by the decile
    of the star's rows they hide (their length in bins says little: the stars' coverage differs)."""
    W = W.copy()
    ends = W.kind.values != "span"
    tot = W[ends].groupby("star").n_rows.max()
    W["frac"] = W.n_rows / W.star.map(tot) if ends.any() else np.nan
    fb = np.digitize(W.frac.fillna(0).values, FRAC_BINS[1:-1])
    W["cell"] = np.where(ends, W.kind.astype(str) + "_f" + fb.astype(str), "span_L" + W.L.astype(str))
    keep = ~ends | (W.frac.values <= MAX_FRAC)
    return W[keep]


def recal_table(R):
    """Empirical-Bayes correction of the factorised predictive. The MAE head gives independent offsets per bin,
    so a level error shared by all hidden bins (the unknown long-term level of the star, which a model without
    the leaked mu0 must extrapolate) is counted as independent per bin, and fitting one D to many bins turns it
    into a large S. Model the null as D_hat ~ N(m, sD^2 + g^2) per calibration cell; m (bias) and g^2 (shared
    level variance) are set on reference windows (real held-out stars) so that the median of
    (D_hat - m)^2 / (sD^2 + g^2) is the chi2_1 median."""
    R = _recal_keys(R)
    R = R[np.isfinite(R.sD.values) & (R.sD.values > 0)]
    out = []
    for c, g in R.groupby("cell"):
        m = float(np.median(g.D))
        d2, s2 = (g.D.values - m) ** 2, g.sD.values ** 2
        lo, hi = 0.0, 1.0
        if np.median(d2 / s2) <= CHI2_1_MEDIAN:
            hi = 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.median(d2 / (s2 + mid ** 2)) > CHI2_1_MEDIAN else (lo, mid)
        out.append(dict(cell=c, n=len(g), m=m, g=0.5 * (lo + hi), med_sD=float(np.median(g.sD))))
    return pd.DataFrame(out)


def recalibrate(W, T):
    """S_cal = min(S, (D - m)^2 / (2 (sD^2 + g^2))): the Laplace form of the likelihood ratio with the shared level
    variance g^2 added (equal to S where g = 0 and the quadratic approximation holds). Windows without a
    curvature (D at the grid edge) keep the bound (D - m)^2 / (2 g^2). Keeps the raw S as S_raw."""
    W = _recal_keys(W)
    t = T.set_index("cell")
    m, g = W.cell.map(t.m).fillna(0.0).values, W.cell.map(t.g).fillna(0.0).values
    sD = np.nan_to_num(W.sD.values, nan=0.0)
    q = (W.D.values - m) ** 2 / (2 * np.maximum(sD ** 2 + g ** 2, 1e-12))
    return W.assign(S_raw=W.S.values, S=np.minimum(W.S.values, q))


def inject_field(table, prefix, out, n_inj=100, seed=0, depth_range=(0.1, 1.5), dur_range=(0.5, 20.0), shape="box"):
    """Box injections into a fitted field, star parameters refitted on the injected table (as joint.main),
    then the MAE arrays and the joint fit of the injected field, so both searches see identical data."""
    df, d, meta, p = ev.load_fit(prefix, table)
    rng = np.random.default_rng(seed)
    stars = rng.choice(meta["stars"], size=min(n_inj, meta["N"]), replace=False)
    dfi, truth = ev.inject(df, stars, rng, depth_range=depth_range, dur_range=dur_range, log_uniform=True,
                           shape=shape, **ev.selection(p))
    truth["t1_true"] = truth.t0_true + truth.T_true
    truth.to_csv(f"{out}_truth.csv", index=False)
    di, mi = hm.build_data(dfi)
    p2 = hm.fit(p, di, mi["scale"], iters=400, only=ev.STAR_KEYS, verbose=False)
    arr = mae.field_arrays(dfi, di, mi, p2)
    np.savez(f"{out}_mae.npz", **arr)
    print(f"{out}_mae.npz: {len(arr['stars'])} stars; {len(truth)} injected", flush=True)
    kp = joint.noise_kernel(df, d, p, prefix)
    res = joint.run(dfi, di, mi, p2, kp)
    res.to_csv(f"{out}_joint.csv", index=False)
    return truth, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "inject", "recal"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--fields", default="", help="search only these field indices (default all)")
    ap.add_argument("--stars", default="", help="file with star names (one per line) to search")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default="box", choices=["box", "ramp", "asym", "periodic"])
    ap.add_argument("--noleak", action="store_true", help="model trained with mae train --noleak")
    ap.add_argument("--ends", action="store_true", help="add one-sided head/tail windows (persistent changes)")
    o = ap.parse_args()
    if o.cmd == "inject":
        inject_field(o.args[0], o.args[1], o.args[2], n_inj=o.n, seed=o.seed, shape=o.shape)
        return
    if o.cmd == "recal":
        # recal <reference_prefix> <out_tag> <prefix>...: cells fitted on <reference_prefix>_windows.parquet;
        # writes <dir>/<out_tag><name>_{windows.parquet,stars.csv} for each <dir>/<name> prefix
        T = recal_table(pd.read_parquet(f"{o.args[0]}_windows.parquet"))
        print(T.round(4).to_string())
        for pre in o.args[2:]:
            d, nm = os.path.split(pre)
            W = recalibrate(pd.read_parquet(f"{pre}_windows.parquet"), T)
            old = pd.read_csv(f"{pre}_stars.csv").set_index("star")
            best = W.loc[W.groupby("star").S.idxmax()].rename(columns={"S": "S_max"}).reset_index(drop=True)
            best["log_s"], best["refmag"] = best.star.map(old.log_s).values, best.star.map(old.refmag).values
            best["flag"] = flags(best)
            W.drop(columns=["cell"]).to_parquet(os.path.join(d, f"{o.args[1]}{nm}_windows.parquet"))
            best.drop(columns=["cell"]).to_csv(os.path.join(d, f"{o.args[1]}{nm}_stars.csv"), index=False)
            print(nm, calibration(W))
        return
    jax.config.update("jax_enable_x64", False)
    params = mae.load_params(o.args[0])
    data = mae.Data(o.args[2:], noleak=o.noleak)
    idx = np.arange(data.N)
    if o.fields:
        idx = idx[np.isin(data.field, [int(x) for x in o.fields.split(",")])]
    if o.stars:
        names = set(open(o.stars).read().split())
        idx = idx[[n.split(":", 1)[1] in names for n in data.names[idx]]]
    print(f"searching {len(idx)} stars", flush=True)
    W, best = search(params, data, idx, o.args[1], ends=o.ends)
    print(calibration(W))
    print(best.sort_values("S_max", ascending=False).head(15).round(3).to_string())


if __name__ == "__main__":
    main()
