"""Hierarchical plate-systematics + star model for DASCH light curves, with censoring and dropout.

Mean and scatter for star i on plate (solution) p, tau_p = (t_p - 1940)/100:
    mu_ip      = a_i + b_i tau_p + delta_{i,s(p)} + z_p + k_p (r_i - rbar) + c_p (chi_i - chibar)
    delta_{i,s} ~ N(0, ETA^2): star-specific response to each plate series (emulsion x spectrum)
    sigma_ip^2 = e_ip^2 + s_i^2 + v_p^2

Selection model. Soft detection threshold lambda_p = lim_p + Delta with width w; dropout
pi_ip = sigmoid(alpha_p + beta_i) (matching failures, defects, source splitting); hard
CLOSE_TO_LIMITING cut at lim_p - 0.5 on the observed magnitude:
    with outcome probabilities q_drop = pi, q_fake = eps(1-pi), q_real = (1-eps)(1-pi):
    good     : log q_real + log t_nu(m | mu, sigma) + log[1 - Phi((m - lambda)/w)]
    CTL      : log[ q_fake + q_real (Phi((mu - lim + 0.5)/sigma) - Phi((mu - lambda)/sqrt(sigma^2+w^2)))_+ ]
    non-det  : log[ q_drop + q_real Phi((mu - lambda)/sqrt(sigma^2+w^2)) ]
(eps = false near-limit matches, which is why DASCH rejects CLOSE_TO_LIMITING rows by default)
The detection factor on good rows is what pins Delta: without it every censored term prefers
Delta -> -inf.

Priors: plate params ~ N(series mean, FIXED scale) (joint MAP over hyper-scales is a funnel),
non-centred (stored z, k, c, alpha are deviations from the series means);
b_i ~ Cauchy(0, B_SCALE). Gauge: b and (a - r) projected onto span{1, chi, r}^perp.
Optimisation: L-BFGS in a diagonally preconditioned space x = x_tilde * scale (scale ~ 1/sqrt(n)).

Usage: python -m dasch_century.hiermodel <table.parquet> <out_prefix> [iters]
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
B_SCALE = 0.05          # mag/century, Cauchy prior scale on secular slopes
T0 = 1940.0
CTL_MARGIN = 0.5
E_CENS = 0.15           # assumed photometric error for censored rows
# fixed hyper-scales (see module docstring)
TAU = dict(z=0.5, k=0.1, c=0.1, log_v=0.7, alpha=1.5, beta=1.0)
LOG_V0 = np.log(0.1)
ETA = 0.12              # sd of star x series offsets delta_{i,s} (measured: 0.12 mag rms in residuals)
LOG_S0, LOG_S_SD = np.log(0.05), 1.5

PLATE_KEYS = ("z", "k", "c", "log_v", "alpha")
STAR_KEYS = ("a_dev", "b", "log_s", "beta")


# ----------------------------------------------------------------------------------------------
MIN_GOOD_PER_STAR = 100
UNINFORMATIVE_DEPTH = -1.5   # drop non-detections on plates with lim < refmag - 1.5 (Phi ~ 1)


def select_rows(df):
    """Stars with >= MIN_GOOD_PER_STAR good detections; drop uninformative shallow non-detections."""
    df = df[np.isfinite(df.color)]
    ngood = df[df.cens == 0].groupby("star").size()
    df = df[df.star.isin(ngood[ngood >= MIN_GOOD_PER_STAR].index)]
    shallow = (df.cens == 1) & (df.limiting_mag_local < df.refmag + UNINFORMATIVE_DEPTH)
    return df[~shallow].reset_index(drop=True)


def build_data(df):
    df = df.copy()
    stars, si = np.unique(df.star.values, return_inverse=True)
    plates, pi = np.unique(df.plate.values, return_inverse=True)
    pser = df.groupby("plate").series.first().reindex(plates).values
    series, ps = np.unique(pser, return_inverse=True)
    st = df.groupby("star")[["refmag", "color"]].first().reindex(stars)
    r, chi = st.refmag.values, st.color.values
    G = np.column_stack([np.ones_like(r), chi - chi.mean(), r - r.mean()])
    GtGinvGt = np.linalg.solve(G.T @ G, G.T)
    good = (df.cens.values == 0)
    ctl = (df.cens.values == 1) & np.isclose(df.L.values, df.limiting_mag_local.values - CTL_MARGIN)
    e = np.where(good, df.err.values, E_CENS)
    e = np.where(np.isfinite(e), np.clip(e, 0.02, 2.0), E_CENS)
    tau = (df.year.values - T0) / 100.0
    pair = si.astype(np.int64) * len(series) + ps[pi]
    pairs, xi = np.unique(pair, return_inverse=True)
    ng_x = np.bincount(xi, weights=good, minlength=len(pairs)) + 1.0
    n_p = np.bincount(pi, minlength=len(plates)).astype(float)
    n_i = np.bincount(si, minlength=len(stars)).astype(float)
    ng_p = np.bincount(pi, weights=good, minlength=len(plates)) + 1.0
    ng_i = np.bincount(si, weights=good, minlength=len(stars)) + 1.0
    tau_sd = np.sqrt(np.bincount(si, weights=tau ** 2, minlength=len(stars)) / n_i) + 0.05
    # diagonal preconditioner: x = scale * x_tilde
    ng_s = np.bincount(ps, weights=ng_p, minlength=len(series)) + 1.0
    n_s = np.bincount(ps, weights=n_p, minlength=len(series)) + 1.0
    n_ctl = ((df.cens.values == 1) & np.isclose(df.L.values, df.limiting_mag_local.values - CTL_MARGIN)).sum() + 1.0
    scale = dict(z=0.15 / np.sqrt(ng_p), k=0.3 / np.sqrt(ng_p), c=0.3 / np.sqrt(ng_p),
                 log_v=1.0 / np.sqrt(ng_p), alpha=2.0 / np.sqrt(n_p),
                 a_dev=0.15 / np.sqrt(ng_i), b=0.15 / np.sqrt(ng_i) / tau_sd,
                 log_s=1.0 / np.sqrt(ng_i), beta=2.0 / np.sqrt(n_i),
                 zeta=0.15 / np.sqrt(ng_s), kappa=0.3 / np.sqrt(ng_s), gamma=0.3 / np.sqrt(ng_s),
                 alpha_bar=2.0 / np.sqrt(n_s),
                 Delta=np.asarray(0.3 / np.sqrt(n_ctl)), log_w=np.asarray(1.0 / np.sqrt(n_ctl)),
                 epsc_logit=np.asarray(3.0 / np.sqrt(n_ctl)),
                 dss=1.0 / np.sqrt(ng_x / 0.15 ** 2 + 1.0 / ETA ** 2))
    d = dict(
        si=jnp.asarray(si), pi=jnp.asarray(pi), ps=jnp.asarray(ps), tau=jnp.asarray(tau),
        xi=jnp.asarray(xi), pair_star=jnp.asarray(pairs // len(series)),
        m=jnp.asarray(np.where(good, df.m.values, 0.0)), e=jnp.asarray(e),
        good=jnp.asarray(good), ctl=jnp.asarray(ctl), lim=jnp.asarray(df.limiting_mag_local.values),
        r=jnp.asarray(r - r.mean()), chi=jnp.asarray(chi - chi.mean()), rabs=jnp.asarray(r),
        G=jnp.asarray(G), GtGinvGt=jnp.asarray(GtGinvGt),
    )
    meta = dict(stars=stars, plates=plates, series=series, plate_series=pser,
                plate_year=df.groupby("plate").year.median().reindex(plates).values,
                refmag=r, color=chi, N=len(stars), P=len(plates), S=len(series),
                scale={k: jnp.asarray(v) for k, v in scale.items()},
                n_good_plate=ng_p - 1, n_pairs=len(pairs))
    return d, meta


def init_params(d, meta, df):
    N, P, S = meta["N"], meta["P"], meta["S"]
    g = df[df.cens == 0]
    a0 = g.groupby("star").m.median().reindex(meta["stars"])
    a0 = a0.fillna(pd.Series(meta["refmag"], index=meta["stars"])).values
    res = g.m.values - g.star.map(pd.Series(a0, index=meta["stars"])).values
    zp = pd.Series(res).groupby(g.plate.values).median().reindex(meta["plates"]).fillna(0.0).values
    rs = pd.Series(res - pd.Series(zp, index=meta["plates"]).reindex(g.plate.values).values)
    s0 = rs.groupby(g.star.values).apply(lambda x: 1.4826 * np.median(np.abs(x - x.median())))
    s0 = s0.reindex(meta["stars"]).fillna(0.15).values
    logit05 = np.log(0.05 / 0.95)
    return dict(
        a_dev=jnp.asarray(a0 - meta["refmag"]), b=jnp.zeros(N), dss=jnp.zeros(meta["n_pairs"]),
        log_s=jnp.asarray(np.log(np.clip(np.sqrt(np.maximum(s0 ** 2 - 0.12 ** 2, 0)), 0.02, None))),
        beta=jnp.zeros(N),
        z=jnp.asarray(zp), k=jnp.zeros(P), c=jnp.zeros(P), log_v=jnp.full(P, LOG_V0),
        alpha=jnp.zeros(P),
        zeta=jnp.zeros(S), kappa=jnp.zeros(S), gamma=jnp.zeros(S), alpha_bar=jnp.full(S, logit05),
        Delta=jnp.asarray(0.0), log_w=jnp.asarray(np.log(0.2)), epsc_logit=jnp.asarray(-3.0),
    )


def to_tilde(p, scale):
    return {k: (v / scale[k] if k in scale else v) for k, v in p.items()}


def from_tilde(u, scale):
    return {k: (v * scale[k] if k in scale else v) for k, v in u.items()}


# ----------------------------------------------------------------------------------------------
def perp(x, d):
    return x - d["G"] @ (d["GtGinvGt"] @ x)


def constrained(p, d):
    return d["rabs"] + perp(p["a_dev"], d), perp(p["b"], d)


def plate_effective(p, d):
    """Non-centred parametrisation: stored z, k, c, alpha are deviations from series means."""
    ps = d["ps"]
    return dict(z=p["zeta"][ps] + p["z"], k=p["kappa"][ps] + p["k"], c=p["gamma"][ps] + p["c"],
                alpha=p["alpha_bar"][ps] + p["alpha"])


def mu_sigma(p, d):
    a, b = constrained(p, d)
    q = plate_effective(p, d)
    si, pi = d["si"], d["pi"]
    mu = (a[si] + b[si] * d["tau"] + p["dss"][d["xi"]]
          + q["z"][pi] + q["k"][pi] * d["r"][si] + q["c"][pi] * d["chi"][si])
    var0 = jnp.exp(2 * p["log_s"])[si] + jnp.exp(2 * p["log_v"])[pi]
    return mu, var0


def dropout_logits(p, d):
    return plate_effective(p, d)["alpha"][d["pi"]] + p["beta"][d["si"]]


def row_terms(mu, var0, eta, m, e, good, ctl, lim, Delta, log_w, log_epsc):
    """Per-row log-likelihood of a categorical outcome {good(m), CTL, non-det} per (star, plate):
    q_drop = pi, q_fake = eps (1-pi), q_real = (1-eps)(1-pi)."""
    lpi, l1mpi = jax.nn.log_sigmoid(eta), jax.nn.log_sigmoid(-eta)
    log_eps = log_epsc
    log_1meps = jnp.log1p(-jnp.exp(log_epsc))
    lq_real, lq_fake = log_1meps + l1mpi, log_eps + l1mpi
    w = jnp.exp(log_w)
    lam = lim + Delta
    sig = jnp.sqrt(e ** 2 + var0)
    sig_c = jnp.sqrt(E_CENS ** 2 + var0)
    sig_cw = jnp.sqrt(sig_c ** 2 + w ** 2)
    ll_good = (lq_real + student_t.logpdf((m - mu) / sig, NU) - jnp.log(sig)
               + norm.logcdf(-(m - lam) / w))
    p_band = jnp.clip(norm.cdf((mu - (lim - CTL_MARGIN)) / sig_c) - norm.cdf((mu - lam) / sig_cw), 1e-12, None)
    ll_ctl = jnp.logaddexp(lq_fake, lq_real + jnp.log(p_band))
    ll_nd = jnp.logaddexp(lpi, lq_real + norm.logcdf((mu - lam) / sig_cw))
    return jnp.where(good, ll_good, jnp.where(ctl, ll_ctl, ll_nd))


def row_loglik(p, d, mu=None, var0=None):
    if mu is None:
        mu, var0 = mu_sigma(p, d)
    return row_terms(mu, var0, dropout_logits(p, d), d["m"], d["e"], d["good"], d["ctl"],
                     d["lim"], p["Delta"], p["log_w"], jax.nn.log_sigmoid(p["epsc_logit"]))


def log_prior(p, d):
    lp = jnp.sum(norm.logpdf(p["z"], 0.0, TAU["z"]))
    lp += jnp.sum(norm.logpdf(p["k"], 0.0, TAU["k"]))
    lp += jnp.sum(norm.logpdf(p["c"], 0.0, TAU["c"]))
    lp += jnp.sum(norm.logpdf(p["log_v"], LOG_V0, TAU["log_v"]))
    lp += jnp.sum(norm.logpdf(p["alpha"], 0.0, TAU["alpha"]))
    lp += jnp.sum(norm.logpdf(p["beta"], 0.0, TAU["beta"]))
    lp += jnp.sum(norm.logpdf(p["dss"], 0.0, ETA))
    _, b = constrained(p, d)
    lp += jnp.sum(-jnp.log1p((b / B_SCALE) ** 2))
    lp += jnp.sum(norm.logpdf(p["log_s"], LOG_S0, LOG_S_SD))
    lp += jnp.sum(norm.logpdf(p["zeta"], 0, 0.5)) + jnp.sum(norm.logpdf(p["kappa"], 0, 0.3))
    lp += jnp.sum(norm.logpdf(p["gamma"], 0, 0.3)) + jnp.sum(norm.logpdf(p["alpha_bar"], -3.0, 1.5))
    lp += norm.logpdf(p["Delta"], 0.0, 0.5) + norm.logpdf(p["log_w"], np.log(0.2), 0.7)
    lp += norm.logpdf(p["epsc_logit"], -3.0, 2.0)
    return lp


def neg_log_post(p, d):
    return -(jnp.sum(row_loglik(p, d)) + log_prior(p, d))


def fit(p, d, scale, iters=1500, tol=1e-9, verbose=True, only=None):
    """MAP by L-BFGS in the preconditioned space. `only`: optimise just these keys (others frozen)."""
    frozen = {k: v for k, v in p.items() if only is not None and k not in only}
    free = {k: v for k, v in p.items() if k not in frozen}
    f = jax.jit(lambda u: neg_log_post({**frozen, **from_tilde(u, scale)}, d))
    opt = optax.lbfgs(memory_size=30)
    u = to_tilde(free, scale)
    state = opt.init(u)
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(u, state):
        v, g = vg(u, state=state)
        upd, state = opt.update(g, state, u, value=v, grad=g, value_fn=f)
        return optax.apply_updates(u, upd), state, v, optax.tree.norm(g)

    t0, prev = time.time(), np.inf
    best_v, best_u = np.inf, u
    for it in range(iters):
        u_prev = u
        u, state, v, gn = step(u, state)
        v = float(v)              # objective at u_prev
        if np.isfinite(v) and v < best_v:
            best_v, best_u = v, u_prev
        if verbose and (it % 100 == 0 or it == iters - 1):
            print(f"  it {it:4d}  -logpost {v:.3f}  |g~| {float(gn):.3e}  {time.time() - t0:.0f}s", flush=True)
        if abs(prev - v) < tol * abs(v) and it > 50:
            print(f"  converged at it {it}: -logpost {v:.3f}  |g~| {float(gn):.3e}", flush=True)
            break
        prev = v
    if verbose:
        print(f"  best -logpost {best_v:.3f}", flush=True)
    return {**frozen, **from_tilde(best_u, scale)}


def slope_errors(p, d, N):
    """Laplace error on b_i from the per-star (a_i, b_i) block of the observed information,
    conditional on plate parameters. -d2 loglik/dmu2 per row, clipped at 0."""
    mu, var0 = mu_sigma(p, d)
    eta = dropout_logits(p, d)

    def rowll(mu_r, v0, eta_r, m, e, good, ctl, lim):
        return row_terms(mu_r, v0, eta_r, m, e, good, ctl, lim, p["Delta"], p["log_w"],
                         jax.nn.log_sigmoid(p["epsc_logit"]))

    h = -jax.vmap(jax.grad(jax.grad(rowll)))(mu, var0, eta, d["m"], d["e"], d["good"], d["ctl"], d["lim"])
    h = jnp.clip(h, 0.0, None)
    tau, si, xi = d["tau"], d["si"], d["xi"]
    Haa = jax.ops.segment_sum(h, si, N)
    Hab = jax.ops.segment_sum(h * tau, si, N)
    Hbb = jax.ops.segment_sum(h * tau ** 2, si, N)
    # marginalise the star x series offsets delta_{i,s}: Schur complement per (i, s) block
    X = int(d["pair_star"].shape[0])
    hs = jax.ops.segment_sum(h, xi, X)
    hts = jax.ops.segment_sum(h * tau, xi, X)
    den = hs + 1.0 / ETA ** 2
    ps_ = d["pair_star"]
    Haa = Haa - jax.ops.segment_sum(hs * hs / den, ps_, N)
    Hab = Hab - jax.ops.segment_sum(hs * hts / den, ps_, N)
    Hbb = Hbb - jax.ops.segment_sum(hts * hts / den, ps_, N)
    return np.sqrt(np.asarray(Haa / (Haa * Hbb - Hab ** 2)))


def main(table, prefix, iters=1500):
    df = select_rows(pd.read_parquet(table))
    d, meta = build_data(df)
    print(f"N={meta['N']} stars, P={meta['P']} plates, S={meta['S']} series, rows={len(d['m'])}")
    p = init_params(d, meta, df)
    p = fit(p, d, meta["scale"], iters=iters)
    a, b = constrained(p, d)
    eb = slope_errors(p, d, meta["N"])
    res = pd.DataFrame(dict(star=meta["stars"], refmag=meta["refmag"], color=meta["color"],
                            a=np.asarray(a), b=np.asarray(b), eb=eb, zb=np.asarray(b) / eb,
                            s=np.exp(np.asarray(p["log_s"])), beta=np.asarray(p["beta"])))
    res.to_csv(f"{prefix}_stars.csv", index=False)
    q = plate_effective(p, d)
    pl = pd.DataFrame(dict(plate=meta["plates"], series=meta["plate_series"], year=meta["plate_year"],
                           n_good=meta["n_good_plate"], z=np.asarray(q["z"]), k=np.asarray(q["k"]),
                           c=np.asarray(q["c"]), v=np.exp(np.asarray(p["log_v"])),
                           dropout=np.asarray(jax.nn.sigmoid(q["alpha"]))))
    pl.to_csv(f"{prefix}_plates.csv", index=False)
    np.savez(f"{prefix}_params.npz", **{k: np.asarray(v) for k, v in p.items()})
    print(f"Delta={float(p['Delta']):+.3f}  w={float(jnp.exp(p['log_w'])):.3f}  "
          f"eps_ctl={float(jax.nn.sigmoid(p['epsc_logit'])):.3f}  "
          f"median plate dropout={float(np.median(pl.dropout)):.3f}")
    z = res.zb
    print(f"z_b: median {z.median():+.2f}, robust sd {1.4826 * np.median(np.abs(z - z.median())):.2f}, "
          f"|z|>3: {(z.abs() > 3).sum()}/{len(z)}, |z|>5: {(z.abs() > 5).sum()}")
    return res, pl, p


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:4]))
