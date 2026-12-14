"""Joint event + null fit per star (profile likelihood), plates frozen at the global fit.

For star i with frozen plate terms P_ip = z_p + k_p r_i + c_p chi_i (and v_p, alpha_p, globals):

    mu_ip = a_i + b_i tau_p + delta_{i,s(p)} + P_ip + D * 1[e0 <= t_p < e1]        (box, T = e1 - e0)

theta_i = (a_i, b_i, log s_i, beta_i, delta_{i,1..S}). The statistic is a profile log-posterior ratio

    Lambda_joint = max_{theta, D, e0, e1} log p(data_i, theta | event) - max_theta log p(data_i, theta | null)

so the null parameters are re-optimised *with* the event term and can no longer absorb it.

Continuous parameters. Levenberg-Marquardt with a Gauss-Newton Hessian J^T [-d2 l/dlat2]_+ J through the three
per-row latents (mu, var0, eta), vmapped over batches of stars bucketed by row count.

Edges. The likelihood is piecewise constant in e0, e1: it only changes when an edge crosses a night with plates.
So edges are never moved by gradients. They are profiled (other parameters fixed): first on a 0.1-yr grid of
+-10 yr, then exactly over the inter-night intervals around the current edge (+-128 nights); LM follows each
search. The edge posterior is exact on the intervals: p(interval k) ~ exp(-nlp_k) * width_k, uniform inside, so
sd^2 = sum_k p_k (mid_k - mean)^2 + sum_k p_k width_k^2 / 12. A soft (sigmoid) box is avoided on purpose:
undimmed detections just outside an event carry much more information than censored rows just inside, so
soft edges are pulled inward by about the softness scale.

Initialisation. A star x series offset delta_{i,s} can absorb an event when series s observed the star mostly
during the event, and then the scan of the null residuals shows only a fragment. Event fits therefore start from a fine
scan (0.25-yr starts, 0.5-yr durations) of the delta-free null with delta = 0 (best window, best dimming, best
brightening), plus the best window of the full null with its deltas.

Depth error. Var(D) = sandwich + drift + edges:
  * sandwich H^-1 M H^-1 with the exact Hessian of the continuous parameters (GN if not positive definite) and
    M the outer product of per-row scores summed within nights (plates of one night share conditions);
  * drift: the residuals have season- to decade-scale correlation (noise.py). D-hat responds linearly to a
    per-row magnitude shift X_r with weights c = [H_GN^-1 J_mu^T diag(h_mu)]_D, so Var_drift = c^T K c
    with the fitted kernel K, same-night pairs excluded;
  * edges: D-hat re-solved (one Newton step) with each edge moved by +-1 posterior sd.

Usage: python -m dasch_century.joint <table.parquet> <fit_prefix> [n_inj=100] [seed=0]
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.stats import norm

from . import events as ev
from . import hiermodel as hm
from . import noise

T_MIN = 0.5             # yr, shortest box
EDGE_LO, EDGE_HI = 1875.0, 2000.0
D_PRIOR_SD = 3.0
N_ITER = 30
N_REFINE = 2            # edge-profile + LM rounds
N_ITER_REF = 10
EDGE_OFFS = np.linspace(-10.0, 10.0, 201)   # coarse edge grid
N_FINE = 256                                  # inter-night intervals in the exact edge search
BATCH = 16
INIT_START = np.arange(1880.0, 1995.0, 0.25)
INIT_T = np.concatenate([np.arange(0.5, 20.0, 0.5), np.arange(20.0, 60.01, 1.0)])


# ----------------------------------------------------------------------------------------------
def star_tensors(p, d, meta, df):
    """Pad per-star row data to (N, R) arrays. Plate terms are evaluated at the global fit."""
    q = hm.plate_effective(p, d)
    si, pi = np.asarray(d["si"]), np.asarray(d["pi"])
    r, chi = np.asarray(d["r"]), np.asarray(d["chi"])
    P = np.asarray(q["z"])[pi] + np.asarray(q["k"])[pi] * r[si] + np.asarray(q["c"])[pi] * chi[si]
    vv = np.exp(2 * np.asarray(p["log_v"]))[pi]
    al = np.asarray(q["alpha"])[pi]
    ser = np.asarray(d["ps"])[pi]
    night = np.floor(df.year.values * 365.25).astype(np.int64)
    cols = dict(P=P, vv=vv, al=al, ser=ser, night=night, tau=np.asarray(d["tau"]), year=df.year.values,
                m=np.asarray(d["m"]), e=np.asarray(d["e"]), good=np.asarray(d["good"]),
                ctl=np.asarray(d["ctl"]), lim=np.asarray(d["lim"]))
    N = meta["N"]
    order = np.argsort(si, kind="stable")
    bounds = np.searchsorted(si[order], np.arange(N + 1))
    R = int(np.max(np.diff(bounds)))
    R = int(np.ceil(R / 256) * 256)
    out = {k: np.zeros((N, R), dtype=(np.int32 if k in ("ser", "night") else bool if k in ("good", "ctl") else float))
           for k in cols}
    mask = np.zeros((N, R), bool)
    for i in range(N):
        idx = order[bounds[i]:bounds[i + 1]]
        n = len(idx)
        for k, v in cols.items():
            out[k][i, :n] = v[idx]
        out["night"][i, :n] = np.unique(night[idx], return_inverse=True)[1]   # local night index 0..R-1
        mask[i, :n] = True
    out["mask"] = mask
    out["lim"][~mask] = -99.0   # padded rows: trivially censored, Phi -> 1
    # inter-night intervals for the edge search: boundaries [EDGE_LO, night times..., EDGE_HI]
    h = N_FINE // 2
    mid = np.full((N, R + 1 + 2 * h), EDGE_HI)
    wid = np.zeros((N, R + 1 + 2 * h))
    for i in range(N):
        n = mask[i].sum()
        nt = np.bincount(out["night"][i, :n], out["year"][i, :n]) / np.bincount(out["night"][i, :n])
        bnd = np.concatenate([[EDGE_LO], nt, [EDGE_HI]])
        k = len(bnd) - 1
        mid[i, h:h + k] = 0.5 * (bnd[1:] + bnd[:-1])
        wid[i, h:h + k] = np.diff(bnd)
        mid[i, :h] = EDGE_LO
    out["imid"], out["iwid"] = mid, wid
    return {k: jnp.asarray(v) for k, v in out.items()}


def theta_init(p, d, meta):
    a, b = (np.asarray(x) for x in hm.constrained(p, d))
    S = meta["S"]
    dss = np.zeros((meta["N"], S))
    pair_star = np.asarray(d["pair_star"])
    # recover the series of each (star, series) pair from the row table
    xi, si, ps = np.asarray(d["xi"]), np.asarray(d["si"]), np.asarray(d["ps"])[np.asarray(d["pi"])]
    pair_series = np.zeros(len(pair_star), int)
    pair_series[xi] = ps
    dss[pair_star, pair_series] = np.asarray(p["dss"])
    th = np.column_stack([a, b, np.asarray(p["log_s"]), np.asarray(p["beta"]), dss])
    return jnp.asarray(th)


# ----------------------------------------------------------------------------------------------
def make_model(glob, S):
    """Latent map x -> (mu, var0, eta) per row, the per-row log-likelihood of the latents, and the prior.
    x = [a, b, log_s, beta, delta_1..S, D, e0, e1]."""
    Delta, log_w, log_epsc = glob

    def lat(x, row):
        a, b, log_s, beta = x[0], x[1], x[2], x[3]
        dss = x[4:4 + S]
        D, e0, e1 = x[4 + S], x[5 + S], x[6 + S]
        mu = a + b * row["tau"] + dss[row["ser"]] + row["P"] + D * box(row["year"], e0, e1)
        var0 = jnp.exp(2 * log_s) + row["vv"]
        eta = row["al"] + beta
        return jnp.stack([mu, var0, eta])

    def rowll(l, m, e, good, ctl, lim, mask):
        ll = hm.row_terms(l[0], l[1], l[2], m, e, good, ctl, lim, Delta, log_w, log_epsc)
        return jnp.where(mask, ll, 0.0)

    def sum_ll(L, row):
        return jnp.sum(rowll(L, row["m"], row["e"], row["good"], row["ctl"], row["lim"], row["mask"]))

    def prior(x):
        b, log_s, beta, dss, D = x[1], x[2], x[3], x[4:4 + S], x[4 + S]
        return (-jnp.log1p((b / hm.B_SCALE) ** 2) + norm.logpdf(log_s, hm.LOG_S0, hm.LOG_S_SD)
                + norm.logpdf(beta, 0.0, hm.TAU["beta"]) + jnp.sum(norm.logpdf(dss, 0.0, hm.ETA))
                + norm.logpdf(D, 0.0, D_PRIOR_SD))

    def nlp(x, row):
        return -(sum_ll(lat(x, row), row) + prior(x))

    # per-row curvature of -loglik w.r.t. the 3 latents (diagonal, clipped >= 0)
    def row_curv(l3, m, e, good, ctl, lim, mask):
        h = jax.hessian(lambda q: rowll(q, m, e, good, ctl, lim, mask))(l3)
        return jnp.clip(-jnp.diag(h), 0.0, None)

    def parts(x, row):
        L = lat(x, row)
        gL = jax.grad(sum_ll)(L, row)                                    # (3, R) per-row scores in the latents
        hL = jax.vmap(row_curv, in_axes=(1, 0, 0, 0, 0, 0, 0), out_axes=1)(
            L, row["m"], row["e"], row["good"], row["ctl"], row["lim"], row["mask"])   # (3, R)
        J = jax.jacfwd(lat)(x, row)                                       # (3, R, nx)
        return gL, hL, J

    def grad_gn_hess(x, row):
        gL, hL, J = parts(x, row)
        g = -jnp.einsum("lr,lrn->n", gL, J) - jax.grad(prior)(x)
        H = jnp.einsum("lr,lrn,lrm->nm", hL, J, J) - jax.hessian(prior)(x)
        return g, H

    return dict(nlp=nlp, ggh=grad_gn_hess, parts=parts, prior=prior)


def box(t, e0, e1):
    return ((t >= e0) & (t < e1)).astype(t.dtype)


def lm_solve(nlp, grad_gn_hess, x0, row, free, n_iter=N_ITER):
    """Levenberg-Marquardt with a Gauss-Newton Hessian. `free`: 0/1 mask of optimisable coordinates."""
    fm = free.astype(x0.dtype)

    def body(_, carry):
        x, f, lam = carry
        g, H = grad_gn_hess(x, row)
        g = g * fm
        H = H * fm[:, None] * fm[None, :] + jnp.diag(1.0 - fm)
        Hd = H + lam * jnp.diag(jnp.abs(jnp.diag(H)) + 1e-6)
        step = jnp.linalg.solve(Hd, g)
        step = jnp.where(jnp.isfinite(step), step, 0.0)
        x_new = x - step
        f_new = nlp(x_new, row)
        ok = jnp.isfinite(f_new) & (f_new < f)
        x = jnp.where(ok, x_new, x)
        f = jnp.where(ok, f_new, f)
        lam = jnp.where(ok, jnp.maximum(lam / 3.0, 1e-6), lam * 10.0)
        return x, f, lam

    f0 = nlp(x0, row)
    x, f, _ = jax.lax.fori_loop(0, n_iter, body, (x0, f0, jnp.asarray(1e-2)))
    return x, f


def _edge_valid(x, cand, j, S):
    e0, e1 = x[5 + S], x[6 + S]
    ok = (cand >= EDGE_LO) & (cand <= EDGE_HI)
    return ok & ((cand <= e1 - T_MIN) if j == 5 + S else (cand >= e0 + T_MIN))


def edge_coarse(nlp, x, row, j, S):
    """nlp for edge j (5+S: start, 6+S: end) on a 0.1-yr grid of +-10 yr, everything else fixed."""
    cand = x[j] + jnp.asarray(EDGE_OFFS)
    f = jax.lax.map(lambda c: nlp(x.at[j].set(c), row), cand, batch_size=67)
    return cand, jnp.where(_edge_valid(x, cand, j, S) & jnp.isfinite(f), f, jnp.inf)


def edge_fine(nlp, x, row, j, S):
    """nlp for edge j at the midpoints of the N_FINE inter-night intervals around it (exact profile)."""
    k = jnp.searchsorted(row["imid"], x[j]) - N_FINE // 2        # imid is front-padded by N_FINE // 2
    mid = jax.lax.dynamic_slice(row["imid"], (k,), (N_FINE,))
    wid = jax.lax.dynamic_slice(row["iwid"], (k,), (N_FINE,))
    f = jax.lax.map(lambda c: nlp(x.at[j].set(c), row), mid, batch_size=64)
    ok = _edge_valid(x, mid, j, S) & jnp.isfinite(f) & (wid > 0)
    return mid, wid, jnp.where(ok, f, jnp.inf)


def _move(nlp, x, row, j, cand, f):
    k = jnp.argmin(f)
    return jnp.where(f[k] < nlp(x, row), x.at[j].set(cand[k]), x)


def refine_edges(model, x, row, S, free):
    """Coarse grid search of both edges + LM (N_REFINE rounds), then the exact inter-night search + LM."""
    nlp, ggh = model["nlp"], model["ggh"]
    for _ in range(N_REFINE):
        for j in (5 + S, 6 + S):
            cand, f = edge_coarse(nlp, x, row, j, S)
            x = _move(nlp, x, row, j, cand, f)
        x, _ = lm_solve(nlp, ggh, x, row, free, N_ITER_REF)
    for j in (5 + S, 6 + S):
        mid, _, f = edge_fine(nlp, x, row, j, S)
        x = _move(nlp, x, row, j, mid, f)
    x, _ = lm_solve(nlp, ggh, x, row, free, N_ITER_REF)
    return x, nlp(x, row)


def edge_posterior(nlp, x, row, S):
    """Posterior mean and sd of each edge over the inter-night intervals (flat prior, others fixed)."""
    out = []
    for j in (5 + S, 6 + S):
        mid, wid, f = edge_fine(nlp, x, row, j, S)
        w = jnp.where(jnp.isfinite(f), jnp.exp(-(f - jnp.min(f))) * wid, 0.0)
        w = w / jnp.sum(w)
        m = jnp.sum(w * mid)
        out += [m, jnp.sqrt(jnp.sum(w * ((mid - m) ** 2 + wid ** 2 / 12.0)))]
    return jnp.stack(out)                   # [e0_mean, e0_sd, e1_mean, e1_sd]


def depth_error_terms(model, x, row, S, esd):
    """Ingredients of Var(D): Laplace (GN and exact), night-clustered sandwich, drift response c, edge term.
    Continuous parameters are x[:5+S]; edges are fixed. esd = posterior sd of (e0, e1)."""
    nc, iD = 5 + S, 4 + S
    R = row["year"].shape[0]
    nlp = model["nlp"]
    gL, hL, J = model["parts"](x, row)
    Hp = jax.hessian(model["prior"])(x)
    Hc = jax.hessian(lambda xc: nlp(x.at[:nc].set(xc), row))(x[:nc])
    Hgn = jnp.einsum("lr,lrn,lrm->nm", hL, J[:, :, :nc], J[:, :, :nc]) - Hp[:nc, :nc]
    Hi, Hgi = jnp.linalg.inv(Hc), jnp.linalg.inv(Hgn)
    s = jnp.einsum("lr,lrn->rn", gL, J[:, :, :nc])                      # per-row score
    Sn = jax.ops.segment_sum(s, row["night"], num_segments=R)          # summed within nights
    M = Sn.T @ Sn
    min_eig = jnp.min(jnp.linalg.eigvalsh(Hc))
    Bi = jnp.where(min_eig > 0, Hi, Hgi)                               # bread: exact Hessian if PD
    var_sand = (Bi @ M @ Bi)[iD, iD]
    c = (Hgi @ (J[0][:, :nc].T * hL[0]))[iD]                           # dD-hat / d(shift of row r)
    # edges: one Newton step of the continuous parameters after moving edge j by +-1 sd
    gc = jax.grad(lambda xx: nlp(xx, row))
    g0 = gc(x)[:nc]
    var_edge = 0.0
    for k, j in enumerate((5 + S, 6 + S)):
        dp = -(Bi @ (gc(x.at[j].add(esd[k]))[:nc] - g0))[iD]
        dm = -(Bi @ (gc(x.at[j].add(-esd[k]))[:nc] - g0))[iD]
        var_edge = var_edge + 0.5 * (dp ** 2 + dm ** 2)
    return jnp.stack([Hgi[iD, iD], Hi[iD, iD], var_sand, var_edge, min_eig]), c


def fit_all(T_, th0, inits, zero_delta, glob, S, verbose=True):
    """th0: (N, 4+S). inits: (N, K, 3) event inits (D, e0, e1); zero_delta: (K,) start with delta = 0.
    Stars are processed in batches of similar row count (row buckets) to keep padding small."""
    N = inits.shape[0]
    model = make_model(glob, S)
    nlp, ggh = model["nlp"], model["ggh"]
    free_null = jnp.concatenate([jnp.ones(4 + S), jnp.zeros(3)])
    free_evt = jnp.concatenate([jnp.ones(5 + S), jnp.zeros(2)])
    zd = jnp.asarray(zero_delta, dtype=float)

    @jax.jit
    def solve_batch(th, ini, rows):
        def one(th_i, ini_i, row_i):
            x0 = jnp.concatenate([th_i, jnp.array([0.0, 1930.0, 1950.0])])
            xn, fn = lm_solve(nlp, ggh, x0, row_i, free_null)

            def evt(e, z):
                th_e = xn[:4 + S].at[4:].multiply(1.0 - z)
                x0e = jnp.concatenate([th_e, e])
                xe, _ = lm_solve(nlp, ggh, x0e, row_i, free_evt)
                return refine_edges(model, xe, row_i, S, free_evt)

            xe, fe = jax.vmap(evt)(ini_i, zd)
            k = jnp.argmin(jnp.where(jnp.isfinite(fe), fe, jnp.inf))
            xb = xe[k]
            ep = edge_posterior(nlp, xb, row_i, S)
            vv, c = depth_error_terms(model, xb, row_i, S, ep[jnp.array([1, 3])])
            return xn, fn, xb, fe[k], ep, vv, c, k

        return jax.vmap(one)(th, ini, rows)

    nrows = np.asarray(T_["mask"]).sum(1)
    order = np.argsort(nrows)
    buckets = np.array([1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384])
    out = [None] * N
    t0 = time.time()
    for s in range(0, N, BATCH):
        idx = order[s:s + BATCH]
        R = int(buckets[np.searchsorted(buckets, nrows[idx].max())])
        pad = BATCH - len(idx)
        idx_p = np.concatenate([idx, np.repeat(idx[-1:], pad)])
        rows = {k: v[idx_p][:, :(R + 1 + N_FINE if k in ("imid", "iwid") else R)] for k, v in T_.items()}
        res = solve_batch(th0[idx_p], inits[idx_p], rows)
        res = [np.asarray(r)[: len(idx)] for r in res]
        for j, i in enumerate(idx):
            out[i] = [r[j] for r in res]
        if verbose:
            print(f"  stars {min(s + BATCH, N)}/{N} (R={R})  {time.time() - t0:.0f}s", flush=True)
    xn, fn, xe, fe, ep, vv = (np.stack([o[j] for o in out]) for j in range(6))
    c = [o[6] for o in out]
    kbest = np.array([o[7] for o in out])
    # Edges: posterior means (the likelihood is piecewise flat in the edges, and the MAP interval is pulled
    # outward by isolated non-detections next to an event); the MAP edges, where D and Lambda are evaluated,
    # are kept as t0_map, t1_map.
    df = pd.DataFrame(dict(Lambda_joint=fn - fe, D=xe[:, 4 + S], t0=ep[:, 0], t1=ep[:, 2], T=ep[:, 2] - ep[:, 0],
                           et0=ep[:, 1], et1=ep[:, 3], eT=np.hypot(ep[:, 1], ep[:, 3]),
                           t0_map=xe[:, 5 + S], t1_map=xe[:, 6 + S],
                           eD_gn=np.sqrt(np.clip(vv[:, 0], 0, None)), eD_hess=np.sqrt(np.clip(vv[:, 1], 0, None)),
                           eD_sand=np.sqrt(np.clip(vv[:, 2], 0, None)), eD_edge=np.sqrt(np.clip(vv[:, 3], 0, None)),
                           hess_pd=vv[:, 4] > 0, init=kbest,
                           a_evt=xe[:, 0], b_evt=xe[:, 1], b_null=xn[:, 1], a_null=xn[:, 0]))
    df.attrs["x_evt"], df.attrs["x_null"], df.attrs["c"] = xe, xn, c
    return df


def add_drift(res, T_, kp):
    """eD_drift = sqrt(c^T K c) per star (noise.drift_variance) and the total eD."""
    mask, year, night = (np.asarray(T_[k]) for k in ("mask", "year", "night"))
    vd = np.zeros(len(res))
    for i, ci in enumerate(res.attrs["c"]):
        n = int(mask[i].sum())
        vd[i] = noise.drift_variance(np.asarray(ci)[:n], year[i, :n], night[i, :n], kp)
    res["eD_drift"] = np.sqrt(vd)
    res["eD"] = np.sqrt(res.eD_sand ** 2 + vd + res.eD_edge ** 2)
    return res


def scan_inits(p, d, N, years):
    """Event initialisations (D, e0, e1) per star from a fine grid scan of the null-fit residuals:
    best window, best dimming, best brightening."""
    mu, var0 = hm.mu_sigma(p, d)
    l0 = np.asarray(hm.row_loglik(p, d, mu, var0))
    dl = np.stack([np.asarray(hm.row_loglik(p, d, mu + float(D), var0)) - l0 for D in ev.D_GRID], 1)
    si = np.asarray(d["si"])
    order = np.lexsort((years, si))
    si_s, yr_s, dl_s = si[order], years[order], dl[order]
    bounds = np.searchsorted(si_s, np.arange(N + 1))
    inits = np.zeros((N, 3, 3))
    pos, neg = ev.D_GRID > 0, ev.D_GRID < 0
    for i in range(N):
        a, b = bounds[i], bounds[i + 1]
        y = yr_s[a:b]
        C = np.vstack([np.zeros((1, len(ev.D_GRID))), np.cumsum(dl_s[a:b], 0)])
        lo = np.searchsorted(y, INIT_START)
        hi = np.searchsorted(y, INIT_START[:, None] + INIT_T[None, :])
        gain = C[hi] - C[lo][:, None, :]
        for j, sel in enumerate([np.ones_like(pos), pos, neg]):
            g = np.where(sel[None, None, :], gain, -np.inf)
            k = np.unravel_index(np.argmax(g), g.shape)
            st, T = INIT_START[k[0]], INIT_T[k[1]]
            # tighten the window to the first/last plate inside it, edges mid-way to the neighbours
            inside = y[(y >= st) & (y < st + T)]
            if len(inside):
                lo_y, hi_y = inside[0], inside[-1]
                prev_y = y[y < lo_y][-1] if np.any(y < lo_y) else lo_y - 0.5
                next_y = y[y > hi_y][0] if np.any(y > hi_y) else hi_y + 0.5
                st, en = 0.5 * (prev_y + lo_y), 0.5 * (hi_y + next_y)
            else:
                en = st + T
            inits[i, j] = [ev.D_GRID[k[2]], st, max(en, st + T_MIN)]
    return inits


def all_inits(p, d, N, years):
    """Scan of the delta-free null (start with delta = 0): best, best dimming, best brightening;
    plus the best window of the full null (start from its deltas)."""
    p0 = dict(p, dss=jnp.zeros_like(p["dss"]))
    a = scan_inits(p0, d, N, years)
    b = scan_inits(p, d, N, years)
    return jnp.asarray(np.concatenate([a, b[:, :1]], 1)), np.array([1, 1, 1, 0])


def run(df, d, meta, p, kp, verbose=True):
    T_ = star_tensors(p, d, meta, df)
    th0 = theta_init(p, d, meta)
    inits, zd = all_inits(p, d, meta["N"], df.year.values)
    glob = (p["Delta"], p["log_w"], jax.nn.log_sigmoid(p["epsc_logit"]))
    out = fit_all(T_, th0, inits, zd, glob, meta["S"], verbose=verbose)
    out = add_drift(out, T_, kp)
    out["star"] = meta["stars"]
    return out


def save(res, stem):
    """CSV of the summary plus npz with the full per-star solutions (x = [a, b, log_s, beta, delta_1..S, D, e0, e1])."""
    res.to_csv(f"{stem}.csv", index=False)
    np.savez(f"{stem}_x.npz", x_evt=res.attrs["x_evt"], x_null=res.attrs["x_null"], star=res.star.values)


def noise_kernel(df, d, p, prefix):
    path = f"{prefix}_noise.json"
    if os.path.exists(path):
        with open(path) as f:
            return {k: v for k, v in json.load(f).items() if k in ("A_s", "l_s", "A_l", "l_l")}
    kp = noise.main_from(df, d, p, prefix)
    return {k: kp[k] for k in ("A_s", "l_s", "A_l", "l_l")}


def summarize(rec, clean):
    for q in [0.95, 0.99, 1.0]:
        thr = np.quantile(clean, q)
        hit = rec.Lambda_joint > thr
        print(f"threshold = {q:.0%} quantile of non-injected ({thr:.1f}): completeness {hit.mean():.2f} ({hit.sum()}/{len(rec)})")
    rsd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    dD = rec.D - rec.D_true
    print(f"depth: median bias {np.median(dD):+.3f} mag, robust sd {rsd(dD):.3f}")
    for col in ["eD_gn", "eD_hess", "eD_sand", "eD"]:
        z = dD / rec[col]
        print(f"  pull with {col:8s}: median {np.median(z):+.2f}, robust sd {rsd(z):.2f}, "
              f"|z|<1: {np.mean(np.abs(z) < 1):.2f}, |z|<2: {np.mean(np.abs(z) < 2):.2f}   (median err {rec[col].median():.3f})")
    for e, et, tt in [("t0", "et0", "t0_true"), ("t1", "et1", "t1_true")]:
        z = rec[e] - rec[tt]
        zz = z / rec[et]
        print(f"{e}: median error {np.median(z):+.2f} yr, robust sd {rsd(z):.2f}, median |err| {np.median(np.abs(z)):.2f}; "
              f"pull robust sd {rsd(zz):.2f}, |z|<1: {np.mean(np.abs(zz) < 1):.2f}, |z|<2: {np.mean(np.abs(zz) < 2):.2f}")
    dT = rec["T"] - rec.T_true
    zT = dT / rec.eT
    print(f"T: median dT {np.median(dT):+.2f} yr (mean {dT.mean():+.2f}), robust sd {rsd(dT):.2f}; "
          f"pull robust sd {rsd(zT):.2f}, |z|<1: {np.mean(np.abs(zT) < 1):.2f}, |z|<2: {np.mean(np.abs(zT) < 2):.2f}; "
          f"|dT| > 5 yr: {np.sum(np.abs(dT) > 5)} (of which |z| < 3: {np.sum((np.abs(dT) > 5) & (np.abs(zT) < 3))})")


def main(table, prefix, n_inj=100, seed=0):
    df, d, meta, p = ev.load_fit(prefix, table)
    kp = noise_kernel(df, d, p, prefix)
    print(f"drift kernel: {kp}", flush=True)
    print(f"joint fit, null field: N={meta['N']}", flush=True)
    null = run(df, d, meta, p, kp)
    save(null, prefix + "_joint_null")
    print(null.Lambda_joint.describe().round(2).to_string())
    if n_inj == 0:
        return null, None

    rng = np.random.default_rng(seed)
    inj_stars = rng.choice(meta["stars"], size=min(n_inj, meta["N"]), replace=False)
    dfi, truth = ev.inject(df, inj_stars, rng, **ev.selection(p))
    di, mi = hm.build_data(dfi)
    p2 = hm.fit(p, di, mi["scale"], iters=400, only=ev.STAR_KEYS, verbose=False)
    print("joint fit, injected field ...", flush=True)
    inj = run(dfi, di, mi, p2, kp)
    save(inj, prefix + f"_joint_inj_field_seed{seed}")
    truth["t1_true"] = truth.t0_true + truth.T_true
    rec = truth.merge(inj, on="star")
    rec.to_csv(f"{prefix}_joint_inj_seed{seed}.csv", index=False)
    summarize(rec, inj[~inj.star.isin(inj_stars)].Lambda_joint.values)
    return null, rec


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], *(int(x) for x in a[2:4]))
