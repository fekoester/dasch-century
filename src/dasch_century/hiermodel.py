"""Hierarchical plate-systematics + star model for DASCH light curves, with censoring.

    mu_ip = a_i + b_i tau_p + z_p + k_p (r_i - rbar) + c_p (chi_i - chibar)
    sigma_ip^2 = e_ip^2 + s_i^2 + v_p^2

  dropout        : pi_ip = sigmoid(alpha_p + beta_i)  (matching failures, defects, source splitting)
  good detection : log(1 - pi_ip) + Student-t_nu(m_ip | mu_ip, sigma_ip)
  censored       : log[pi_ip + (1 - pi_ip) Phi((mu_ip - L_ip - Delta) / sqrt(sigma0_ip^2 + w^2))]

Priors: z_p, k_p, c_p ~ N(series mean, series scale^2); b_i ~ Cauchy(0, b_scale).
Gauge: b and (a - r) are projected onto span{1, chi, r}^perp (relative photometry).

Usage: python -m dasch_century.hiermodel <table.parquet> <out_prefix>
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from jax.scipy.stats import norm, t as student_t

jax.config.update("jax_enable_x64", True)

NU = 5.0
B_SCALE = 0.05  # mag/century, Cauchy prior scale on secular slopes
T0 = 1940.0


# ----------------------------------------------------------------------------------------------
def build_data(df):
    df = df[np.isfinite(df.color)].copy()
    stars, si = np.unique(df.star.values, return_inverse=True)
    plates, pi = np.unique(df.plate.values, return_inverse=True)
    pser = df.groupby("plate").series.first().reindex(plates).values
    series, ps = np.unique(pser, return_inverse=True)
    st = df.groupby("star")[["refmag", "color"]].first().reindex(stars)
    r = st.refmag.values
    chi = st.color.values
    G = np.column_stack([np.ones_like(r), chi - chi.mean(), r - r.mean()])
    # projector onto span(G)^perp, applied as x - G (G^T G)^{-1} G^T x (no dense N x N matrix)
    GtGinvGt = np.linalg.solve(G.T @ G, G.T)
    good = df.cens.values == 0
    e = np.where(good, df.err.values, 0.0)
    e = np.where(np.isfinite(e), np.clip(e, 0.02, 2.0), 0.15)
    d = dict(
        si=jnp.asarray(si), pi=jnp.asarray(pi), ps=jnp.asarray(ps),
        tau=jnp.asarray((df.year.values - T0) / 100.0),
        m=jnp.asarray(np.where(good, df.m.values, 0.0)),
        e=jnp.asarray(e), good=jnp.asarray(good),
        L=jnp.asarray(df.L.values),
        r=jnp.asarray(r - r.mean()), chi=jnp.asarray(chi - chi.mean()), rabs=jnp.asarray(r),
        G=jnp.asarray(G), GtGinvGt=jnp.asarray(GtGinvGt),
    )
    meta = dict(stars=stars, plates=plates, series=series, plate_series=pser,
                plate_year=df.groupby("plate").year.median().reindex(plates).values,
                refmag=r, color=chi, N=len(stars), P=len(plates), S=len(series))
    return d, meta


def init_params(d, meta, df):
    N, P, S = meta["N"], meta["P"], meta["S"]
    g = df[(df.cens == 0) & np.isfinite(df.color)]
    a0 = g.groupby("star").m.median().reindex(meta["stars"]).fillna(pd.Series(meta["refmag"], index=meta["stars"])).values
    p = dict(
        a_dev=jnp.asarray(a0 - meta["refmag"]), b=jnp.zeros(N), log_s=jnp.full(N, np.log(0.05)),
        z=jnp.zeros(P), k=jnp.zeros(P), c=jnp.zeros(P), log_v=jnp.full(P, np.log(0.1)),
        zeta=jnp.zeros(S), kappa=jnp.zeros(S), gamma=jnp.zeros(S),
        log_tz=jnp.full(S, np.log(0.2)), log_tk=jnp.full(S, np.log(0.1)), log_tc=jnp.full(S, np.log(0.1)),
        log_vbar=jnp.full(S, np.log(0.1)),
        Delta=jnp.asarray(0.0), log_w=jnp.asarray(np.log(0.2)),
        alpha=jnp.full(P, np.log(0.05 / 0.95)), beta=jnp.zeros(N),
        alpha_bar=jnp.full(S, np.log(0.05 / 0.95)), log_ta=jnp.full(S, np.log(1.0)),
    )
    # warm start: ensemble plate zero-points and per-star scatter from good detections
    res = g.m.values - g.star.map(pd.Series(a0, index=meta["stars"])).values
    zp = pd.Series(res).groupby(g.plate.values).median().reindex(meta["plates"]).fillna(0.0).values
    p["z"] = jnp.asarray(zp)
    rs = pd.Series(res - pd.Series(zp, index=meta["plates"]).reindex(g.plate.values).values)
    s0 = rs.groupby(g.star.values).apply(lambda x: 1.4826 * np.median(np.abs(x - x.median())))
    s0 = s0.reindex(meta["stars"]).fillna(0.15).values
    p["log_s"] = jnp.asarray(np.log(np.clip(np.sqrt(np.maximum(s0 ** 2 - 0.12 ** 2, 0)), 0.02, None)))
    return p


def perp(x, d):
    return x - d["G"] @ (d["GtGinvGt"] @ x)


def constrained(p, d):
    a = d["rabs"] + perp(p["a_dev"], d)
    b = perp(p["b"], d)
    return a, b


def mu_sigma(p, d):
    a, b = constrained(p, d)
    si, pi = d["si"], d["pi"]
    mu = a[si] + b[si] * d["tau"] + p["z"][pi] + p["k"][pi] * d["r"][si] + p["c"][pi] * d["chi"][si]
    var0 = jnp.exp(2 * p["log_s"])[si] + jnp.exp(2 * p["log_v"])[pi]
    return mu, var0


def row_terms(mu, var0, lpi, l1mpi, m, e, good, L, Delta, log_w):
    sig = jnp.sqrt(e ** 2 + var0)
    ll_det = l1mpi + student_t.logpdf((m - mu) / sig, NU) - jnp.log(sig)
    sc = jnp.sqrt(var0 + 0.15 ** 2 + jnp.exp(2 * log_w))
    ll_cen = jnp.logaddexp(lpi, l1mpi + norm.logcdf((mu - L - Delta) / sc))
    return jnp.where(good, ll_det, ll_cen)


def dropout_logits(p, d):
    return p["alpha"][d["pi"]] + p["beta"][d["si"]]


def row_loglik(p, d):
    mu, var0 = mu_sigma(p, d)
    eta = dropout_logits(p, d)
    return row_terms(mu, var0, jax.nn.log_sigmoid(eta), jax.nn.log_sigmoid(-eta),
                     d["m"], d["e"], d["good"], d["L"], p["Delta"], p["log_w"])


def log_prior(p, d):
    ps = d["ps"]
    lp = 0.0
    for x, m, ls in [("z", "zeta", "log_tz"), ("k", "kappa", "log_tk"), ("c", "gamma", "log_tc")]:
        lp += jnp.sum(norm.logpdf(p[x], p[m][ps], jnp.exp(p[ls])[ps]))
    lp += jnp.sum(norm.logpdf(p["log_v"], p["log_vbar"][ps], 0.7))
    lp += jnp.sum(norm.logpdf(p["alpha"], p["alpha_bar"][ps], jnp.exp(p["log_ta"])[ps]))
    lp += jnp.sum(norm.logpdf(p["beta"], 0.0, 1.0))
    lp += norm.logpdf(p["Delta"], 0.0, 0.3) + norm.logpdf(p["log_w"], np.log(0.2), 0.5)
    # proper priors on hyper-scales: without them, series with few plates send tau -> 0 and the
    # MAP objective is unbounded (funnel degeneracy)
    for ls, centre in [("log_tz", 0.1), ("log_tk", 0.05), ("log_tc", 0.05), ("log_vbar", 0.1), ("log_ta", 1.0)]:
        lp += jnp.sum(norm.logpdf(p[ls], np.log(centre), 0.5))
    lp += jnp.sum(norm.logpdf(p["alpha_bar"], np.log(0.05 / 0.95), 1.5))
    _, b = constrained(p, d)
    lp += jnp.sum(-jnp.log1p((b / B_SCALE) ** 2))
    lp += jnp.sum(norm.logpdf(p["log_s"], np.log(0.05), 1.5))
    lp += jnp.sum(norm.logpdf(p["zeta"], 0, 0.5)) + jnp.sum(norm.logpdf(p["kappa"], 0, 0.5)) + jnp.sum(norm.logpdf(p["gamma"], 0, 0.5))
    return lp


def neg_log_post(p, d):
    return -(jnp.sum(row_loglik(p, d)) + log_prior(p, d))


def fit(p, d, iters=2500, verbose=True):
    f = jax.jit(lambda q: neg_log_post(q, d))
    opt = optax.lbfgs()
    state = opt.init(p)
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(p, state):
        v, g = vg(p, state=state)
        upd, state = opt.update(g, state, p, value=v, grad=g, value_fn=f)
        return optax.apply_updates(p, upd), state, v, optax.tree.norm(g)

    t0 = time.time()
    for it in range(iters):
        p, state, v, gn = step(p, state)
        if verbose and (it % 250 == 0 or it == iters - 1):
            print(f"  it {it:4d}  -logpost {float(v):.2f}  |g| {float(gn):.3e}  {time.time() - t0:.0f}s", flush=True)
        if gn < 1e-3:
            break
    return p


def slope_errors(p, d, N):
    """Laplace error on b_i from the per-star (a_i, b_i) block of the observed information,
    conditional on plate parameters. Uses -d2 loglik / dmu2 clipped at 0 per row."""
    mu, var0 = mu_sigma(p, d)
    eta = dropout_logits(p, d)

    def rowll(mu_r, v0, eta_r, m, e, good, L):
        return row_terms(mu_r, v0, jax.nn.log_sigmoid(eta_r), jax.nn.log_sigmoid(-eta_r),
                         m, e, good, L, p["Delta"], p["log_w"])

    h = -jax.vmap(jax.grad(jax.grad(rowll)))(mu, var0, eta, d["m"], d["e"], d["good"], d["L"])
    h = jnp.clip(h, 0.0, None)
    tau, si = d["tau"], d["si"]
    Haa = jax.ops.segment_sum(h, si, N)
    Hab = jax.ops.segment_sum(h * tau, si, N)
    Hbb = jax.ops.segment_sum(h * tau ** 2, si, N)
    var_b = Haa / (Haa * Hbb - Hab ** 2)
    return np.sqrt(np.asarray(var_b))


def main(table, prefix):
    df = pd.read_parquet(table)
    d, meta = build_data(df)
    print(f"N={meta['N']} stars, P={meta['P']} plates, S={meta['S']} series, rows={len(d['m'])}")
    p = init_params(d, meta, df)
    p = fit(p, d)
    a, b = constrained(p, d)
    eb = slope_errors(p, d, meta["N"])
    res = pd.DataFrame(dict(star=meta["stars"], refmag=meta["refmag"], color=meta["color"],
                            a=np.asarray(a), b=np.asarray(b), eb=eb, zb=np.asarray(b) / eb,
                            s=np.exp(np.asarray(p["log_s"])), beta=np.asarray(p["beta"])))
    res.to_csv(f"{prefix}_stars.csv", index=False)
    pl = pd.DataFrame(dict(plate=meta["plates"], series=meta["plate_series"], year=meta["plate_year"],
                           z=np.asarray(p["z"]), k=np.asarray(p["k"]), c=np.asarray(p["c"]),
                           v=np.exp(np.asarray(p["log_v"])),
                           dropout=np.asarray(jax.nn.sigmoid(p["alpha"]))))
    pl.to_csv(f"{prefix}_plates.csv", index=False)
    np.savez(f"{prefix}_params.npz", **{k: np.asarray(v) for k, v in p.items()})
    print(f"Delta={float(p['Delta']):+.3f}  w={float(jnp.exp(p['log_w'])):.3f}  "
          f"median plate dropout={float(jnp.median(jax.nn.sigmoid(p['alpha']))):.3f}")
    z = res.zb
    print(f"z_b: median {z.median():+.2f}, robust sd {1.4826 * np.median(np.abs(z - z.median())):.2f}, "
          f"|z|>3: {(z.abs() > 3).sum()}/{len(z)}, |z|>5: {(z.abs() > 5).sum()}")
    return res, pl, p


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
