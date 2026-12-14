"""Joint event + null fit per star (profile likelihood), plates frozen at the global fit.

For star i with frozen plate terms P_ip = z_p + k_p r_i + c_p chi_i (and v_p, alpha_p, globals):

    mu_ip = a_i + b_i tau_p + delta_{i,s(p)} + P_ip + D * B(t_p; t0, T)
    B(t; t0, T) = sigmoid((t - t0)/kappa) - sigmoid((t - t0 - T)/kappa)        (smoothed box)

theta_i = (a_i, b_i, log s_i, beta_i, delta_{i,1..S}). The statistic is a profile log-posterior ratio

    Lambda_joint = max_{theta, D, t0, T} log p(data_i, theta | event) - max_theta log p(data_i, theta | null)

so the null parameters are re-optimised *with* the event term and can no longer absorb it.
Optimiser: Levenberg-Marquardt with a Gauss-Newton Hessian J^T [-d2 l/dlat2]_+ J through the three
per-row latents (mu, var0, eta), vmapped over batches of stars bucketed by row count. Event initialisations come from the scan:
best overall window, best dimming, best brightening. Laplace error on D comes from the Hessian.

Usage: python -m dasch_century.joint <table.parquet> <fit_prefix> [inj_csv]
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.stats import norm
from scipy.special import expit

from . import events as ev
from . import hiermodel as hm

KAPPA = 0.25            # yr, box edge softness
T_MIN, T_MAX = 0.5, 60.0
D_PRIOR_SD = 3.0
N_ITER = 30
BATCH = 16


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
    cols = dict(P=P, vv=vv, al=al, ser=ser, tau=np.asarray(d["tau"]), year=df.year.values,
                m=np.asarray(d["m"]), e=np.asarray(d["e"]), good=np.asarray(d["good"]),
                ctl=np.asarray(d["ctl"]), lim=np.asarray(d["lim"]))
    N = meta["N"]
    order = np.argsort(si, kind="stable")
    bounds = np.searchsorted(si[order], np.arange(N + 1))
    R = int(np.max(np.diff(bounds)))
    R = int(np.ceil(R / 256) * 256)
    out = {k: np.zeros((N, R), dtype=(np.int32 if k == "ser" else bool if k in ("good", "ctl") else float))
           for k in cols}
    mask = np.zeros((N, R), bool)
    for i in range(N):
        idx = order[bounds[i]:bounds[i + 1]]
        n = len(idx)
        for k, v in cols.items():
            out[k][i, :n] = v[idx]
        mask[i, :n] = True
    out["mask"] = mask
    out["lim"][~mask] = -99.0   # padded rows: trivially censored, Phi -> 1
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
    x = [a, b, log_s, beta, delta_1..S, D, t0, uT]."""
    Delta, log_w, log_epsc = glob

    def box(t, t0, uT):
        T = T_MIN + (T_MAX - T_MIN) * jax.nn.sigmoid(uT)
        return jax.nn.sigmoid((t - t0) / KAPPA) - jax.nn.sigmoid((t - t0 - T) / KAPPA)

    def lat(x, row):
        a, b, log_s, beta = x[0], x[1], x[2], x[3]
        dss = x[4:4 + S]
        D, t0, uT = x[4 + S], x[5 + S], x[6 + S]
        mu = a + b * row["tau"] + dss[row["ser"]] + row["P"] + D * box(row["year"], t0, uT)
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

    def grad_gn_hess(x, row):
        L = lat(x, row)
        gL = jax.grad(sum_ll)(L, row)                                    # (3, R)
        hL = jax.vmap(row_curv, in_axes=(1, 0, 0, 0, 0, 0, 0), out_axes=1)(
            L, row["m"], row["e"], row["good"], row["ctl"], row["lim"], row["mask"])   # (3, R)
        J = jax.jacfwd(lat)(x, row)                                       # (3, R, nx)
        g = -jnp.einsum("lr,lrn->n", gL, J) - jax.grad(prior)(x)
        H = jnp.einsum("lr,lrn,lrm->nm", hL, J, J) - jax.hessian(prior)(x)
        return g, H

    return nlp, grad_gn_hess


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
    _, H = grad_gn_hess(x, row)
    H = H * fm[:, None] * fm[None, :] + jnp.diag(1.0 - fm)
    return x, f, H


def fit_all(T_, th0, inits, glob, S, verbose=True):
    """th0: (N, 4+S). inits: (N, K, 3) event inits (D, t0, T). Stars are processed in batches of
    similar row count (row buckets) to keep padding small. Returns per-star null and best event fits."""
    N = inits.shape[0]
    nlp, ggh = make_model(glob, S)
    nx = 4 + S + 3
    free_null = jnp.concatenate([jnp.ones(4 + S), jnp.zeros(3)])
    free_evt = jnp.ones(nx)

    def uT_of(T):
        z = (jnp.clip(T, T_MIN + 1e-3, T_MAX - 1e-3) - T_MIN) / (T_MAX - T_MIN)
        return jnp.log(z / (1 - z))

    @jax.jit
    def solve_batch(th, ini, rows):
        def one(th_i, ini_i, row_i):
            x0 = jnp.concatenate([th_i, jnp.array([0.0, 1940.0, 0.0])])
            xn, fn, _ = lm_solve(nlp, ggh, x0, row_i, free_null)

            def evt(e):
                x0e = jnp.concatenate([xn[:4 + S], jnp.array([e[0], e[1], uT_of(e[2])])])
                return lm_solve(nlp, ggh, x0e, row_i, free_evt)

            xe, fe, He = jax.vmap(evt)(ini_i)
            k = jnp.argmin(jnp.where(jnp.isfinite(fe), fe, jnp.inf))
            return xn, fn, xe[k], fe[k], He[k]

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
        rows = {k: v[idx_p][:, :R] for k, v in T_.items()}
        res = solve_batch(th0[idx_p], inits[idx_p], rows)
        res = [np.asarray(r)[: len(idx)] for r in res]
        for j, i in enumerate(idx):
            out[i] = [r[j] for r in res]
        if verbose:
            print(f"  stars {min(s + BATCH, N)}/{N} (R={R})  {time.time() - t0:.0f}s", flush=True)
    xn, fn, xe, fe, He = (np.stack([o[j] for o in out]) for j in range(5))
    D = xe[:, 4 + S]
    t0_ = xe[:, 5 + S]
    T = T_MIN + (T_MAX - T_MIN) * expit(xe[:, 6 + S])
    covD = np.array([np.linalg.pinv(h)[4 + S, 4 + S] for h in He])
    df = pd.DataFrame(dict(Lambda_joint=fn - fe, D=D, eD=np.sqrt(np.clip(covD, 0, None)), t0=t0_, T=T,
                           a_evt=xe[:, 0], b_evt=xe[:, 1], b_null=xn[:, 1], a_null=xn[:, 0]))
    df.attrs["x_evt"], df.attrs["x_null"] = xe, xn
    return df


def scan_inits(p, d, N, years):
    """Three event initialisations per star from the grid scan: best, best dimming, best brightening."""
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
        lo = np.searchsorted(y, ev.START_GRID)
        hi = np.searchsorted(y, ev.START_GRID[:, None] + ev.T_GRID[None, :])
        gain = C[hi] - C[lo][:, None, :]
        for j, sel in enumerate([np.ones_like(pos), pos, neg]):
            g = np.where(sel[None, None, :], gain, -np.inf)
            k = np.unravel_index(np.argmax(g), g.shape)
            inits[i, j] = [ev.D_GRID[k[2]], ev.START_GRID[k[0]], max(ev.T_GRID[k[1]], 1.0)]
    return jnp.asarray(inits)


def run(df, d, meta, p, verbose=True):
    T_ = star_tensors(p, d, meta, df)
    th0 = theta_init(p, d, meta)
    inits = scan_inits(p, d, meta["N"], df.year.values)
    glob = (p["Delta"], p["log_w"], jax.nn.log_sigmoid(p["epsc_logit"]))
    out = fit_all(T_, th0, inits, glob, meta["S"], verbose=verbose)
    out["star"] = meta["stars"]
    return out


def save(res, stem):
    """CSV of the summary plus npz with the full per-star solutions (x = [a, b, log_s, beta, delta_1..S, D, t0, uT])."""
    res.to_csv(f"{stem}.csv", index=False)
    np.savez(f"{stem}_x.npz", x_evt=res.attrs["x_evt"], x_null=res.attrs["x_null"], star=res.star.values)


def main(table, prefix, n_inj=100, seed=0):
    df, d, meta, p = ev.load_fit(prefix, table)
    print(f"joint fit, null field: N={meta['N']}", flush=True)
    null = run(df, d, meta, p)
    save(null, prefix + "_joint_null")
    print(null.Lambda_joint.describe().round(2).to_string())

    rng = np.random.default_rng(seed)
    inj_stars = rng.choice(meta["stars"], size=min(n_inj, meta["N"]), replace=False)
    dfi, truth = ev.inject(df, inj_stars, rng)
    di, mi = hm.build_data(dfi)
    p2 = hm.fit(p, di, mi["scale"], iters=400, only=ev.STAR_KEYS, verbose=False)
    print("joint fit, injected field ...", flush=True)
    inj = run(dfi, di, mi, p2)
    save(inj, prefix + f"_joint_inj_field_seed{seed}")
    rec = truth.merge(inj, on="star")
    rec.to_csv(f"{prefix}_joint_inj_seed{seed}.csv", index=False)
    clean = inj[~inj.star.isin(inj_stars)].Lambda_joint.values
    for q in [0.95, 0.99, 1.0]:
        thr = np.quantile(clean, q)
        hit = rec.Lambda_joint > thr
        print(f"threshold = {q:.0%} quantile of non-injected ({thr:.1f}): completeness {hit.mean():.2f} ({hit.sum()}/{len(rec)})")
    dD = rec.D - rec.D_true
    print(f"depth: median bias {np.median(dD):+.3f} mag, robust sd {1.4826 * np.median(np.abs(dD - np.median(dD))):.3f}; "
          f"median pull {np.median(dD / rec.eD):+.2f}, robust sd of pull "
          f"{1.4826 * np.median(np.abs(dD / rec.eD - np.median(dD / rec.eD))):.2f}")
    print(f"t0: median |dt0| {np.median(np.abs(rec.t0 - rec.t0_true)):.2f} yr;  T: median dT {np.median(rec['T'] - rec.T_true):+.2f} yr")
    return null, rec


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], *(int(x) for x in a[2:4]))
