"""Censored matched-filter scan for episodic dimmings/brightenings, plus injection-recovery.

Given a fitted hierarchical model (plates calibrated), for each star i scan box events
    mu_ip -> mu_ip + D * 1[t_p in [t0, t0+T)]
and compute the profile log-likelihood ratio
    Lambda_i = max_{t0, T, D} sum_{p in window} [ l_ip(mu_ip + D) - l_ip(mu_ip) ]
using the full row likelihood (good detections AND censored rows). D on a grid; window sums via
cumulative sums over time-sorted rows.

Injection: dimming boxes added to good detections; detections pushed past the limit become
censored exactly as the DASCH pipeline would censor them (L = lim - 0.5 if within 0.5 mag of the
limit, else L = lim). Injected stars' own parameters (a, b, s, beta) are refit with plate
parameters frozen, so the null fit can partly absorb the event as it would in reality.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from . import hiermodel as hm

D_GRID = np.array([-1.5, -1.0, -0.6, -0.3, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
T_GRID = np.array([1, 2, 4, 6, 8, 12, 16, 20, 30, 40])
START_GRID = np.arange(1885.0, 1990.0, 0.5)


def row_ll_shifted(p, d, mu, var0, eta, shift):
    return hm.row_terms(mu + shift, var0, jax.nn.log_sigmoid(eta), jax.nn.log_sigmoid(-eta),
                        d["m"], d["e"], d["good"], d["L"], p["Delta"], p["log_w"])


def scan(p, d, N, years):
    mu, var0 = hm.mu_sigma(p, d)
    eta = hm.dropout_logits(p, d)
    f = jax.jit(lambda s: row_ll_shifted(p, d, mu, var0, eta, s))
    l0 = np.asarray(f(0.0))
    dl = np.stack([np.asarray(f(float(D))) - l0 for D in D_GRID], 1).astype(np.float64)  # rows x nD
    si = np.asarray(d["si"])
    order = np.lexsort((years, si))
    si_s, yr_s, dl_s = si[order], years[order], dl[order]
    bounds = np.searchsorted(si_s, np.arange(N + 1))
    out = np.zeros((N, 5))
    for i in range(N):
        a, b = bounds[i], bounds[i + 1]
        if b - a < 50:
            out[i] = [0, np.nan, np.nan, np.nan, b - a]
            continue
        y = yr_s[a:b]
        C = np.vstack([np.zeros((1, len(D_GRID))), np.cumsum(dl_s[a:b], 0)])
        lo = np.searchsorted(y, START_GRID)                                    # nS
        hi = np.searchsorted(y, START_GRID[:, None] + T_GRID[None, :])         # nS x nT
        gain = C[hi] - C[lo][:, None, :]                                       # nS x nT x nD
        k = np.unravel_index(np.argmax(gain), gain.shape)
        out[i] = [gain[k], START_GRID[k[0]], T_GRID[k[1]], D_GRID[k[2]], b - a]
    return pd.DataFrame(out, columns=["Lambda", "t0", "T", "D", "nrows"])


# ----------------------------------------------------------------------------------------------
def inject(df, stars, rng, depth_range=(1.0, 2.5), dur_range=(12, 20), year_range=(1895, 1975)):
    """Box dimmings into `stars`. Returns modified copy and truth table."""
    df = df.copy()
    truth = []
    for s in stars:
        D = rng.uniform(*depth_range)
        T = rng.uniform(*dur_range)
        t0 = rng.uniform(year_range[0], year_range[1] - T)
        sel = (df.star == s) & (df.year >= t0) & (df.year < t0 + T)
        good = sel & (df.cens == 0)
        m_new = df.loc[good, "m"] + D
        lim = df.loc[good, "limiting_mag_local"]
        now_cens = m_new > lim - 0.5
        idx_c = m_new.index[now_cens]
        df.loc[idx_c, "cens"] = 1
        df.loc[idx_c, "L"] = np.where(m_new[now_cens] > lim[now_cens], lim[now_cens], lim[now_cens] - 0.5)
        df.loc[idx_c, ["m", "err"]] = np.nan
        df.loc[m_new.index[~now_cens], "m"] = m_new[~now_cens]
        truth.append(dict(star=s, D_true=D, T_true=T, t0_true=t0,
                          n_in=int(sel.sum()), n_good_in=int(good.sum()), n_cens_new=int(now_cens.sum())))
    return df, pd.DataFrame(truth)


def refit_stars(p, d, star_idx, iters=300):
    """Refit a, b, s, beta of selected stars with plate params frozen. Gauge is fixed by the
    frozen plates, so star params are unconstrained here (no projection)."""
    a_full, b_full = hm.constrained(p, d)
    rows = np.isin(np.asarray(d["si"]), star_idx)
    sub = {k: (v[rows] if (hasattr(v, "shape") and v.shape[:1] == d["si"].shape) else v) for k, v in d.items()}
    loc = {s: j for j, s in enumerate(star_idx)}
    sub_si = jnp.asarray(np.vectorize(loc.get)(np.asarray(sub["si"])))
    q0 = dict(a=a_full[star_idx], b=b_full[star_idx], log_s=p["log_s"][star_idx], beta=p["beta"][star_idx])

    def nlp(q):
        pi = sub["pi"]
        mu = (q["a"][sub_si] + q["b"][sub_si] * sub["tau"] + p["z"][pi]
              + p["k"][pi] * d["r"][star_idx][sub_si] + p["c"][pi] * d["chi"][star_idx][sub_si])
        var0 = jnp.exp(2 * q["log_s"])[sub_si] + jnp.exp(2 * p["log_v"])[pi]
        eta = p["alpha"][pi] + q["beta"][sub_si]
        ll = hm.row_terms(mu, var0, jax.nn.log_sigmoid(eta), jax.nn.log_sigmoid(-eta),
                          sub["m"], sub["e"], sub["good"], sub["L"], p["Delta"], p["log_w"])
        lp = (jnp.sum(-jnp.log1p((q["b"] / hm.B_SCALE) ** 2))
              + jnp.sum(jax.scipy.stats.norm.logpdf(q["log_s"], np.log(0.05), 1.5))
              + jnp.sum(jax.scipy.stats.norm.logpdf(q["beta"], 0.0, 1.0)))
        return -(jnp.sum(ll) + lp)

    f = jax.jit(nlp)
    opt = optax.lbfgs()
    st = opt.init(q0)
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(q, st):
        v, g = vg(q, state=st)
        u, st = opt.update(g, st, q, value=v, grad=g, value_fn=f)
        return optax.apply_updates(q, u), st

    q = q0
    for _ in range(iters):
        q, st = step(q, st)
    # write back: express a, b as raw params such that constrained() reproduces them is awkward;
    # instead return a param dict with gauge-free overrides used by mu_sigma_override
    return q


def apply_star_overrides(p, d, star_idx, q):
    """Return (p', d') such that hm.mu_sigma(p', d') uses the refit a, b for star_idx.
    Implemented by turning off the projection (G = 0) and storing a, b directly."""
    a, b = hm.constrained(p, d)
    a = a.at[star_idx].set(q["a"])
    b = b.at[star_idx].set(q["b"])
    p2 = dict(p)
    p2["a_dev"] = a - d["rabs"]
    p2["b"] = b
    p2["log_s"] = p["log_s"].at[star_idx].set(q["log_s"])
    p2["beta"] = p["beta"].at[star_idx].set(q["beta"])
    d2 = dict(d)
    d2["G"] = jnp.zeros_like(d["G"])
    return p2, d2


def load_fit(prefix, table):
    df = pd.read_parquet(table)
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    return df, d, meta, p


def main(table, prefix, n_inj=80, seed=0):
    df, d, meta, p = load_fit(prefix, table)
    dfc = df[np.isfinite(df.color)]
    years = dfc.year.values
    print("scanning null field ...", flush=True)
    null = scan(p, d, meta["N"], years)
    null["star"] = meta["stars"]
    null.to_csv(f"{prefix}_scan_null.csv", index=False)
    print(null.Lambda.describe().round(2).to_string())

    rng = np.random.default_rng(seed)
    cand = null.star[(null.nrows > 1000)].values
    inj_stars = rng.choice(cand, size=min(n_inj, len(cand)), replace=False)
    dfi, truth = inject(dfc, inj_stars, rng)
    di, _ = hm.build_data(dfi)
    idx = np.searchsorted(meta["stars"], inj_stars)
    print(f"refitting {len(idx)} injected stars with plates frozen ...", flush=True)
    q = refit_stars(p, di, idx)
    p2, d2 = apply_star_overrides(p, di, idx, q)
    sc = scan(p2, d2, meta["N"], dfi.year.values)
    sc["star"] = meta["stars"]
    rec = truth.merge(sc, on="star")
    rec.to_csv(f"{prefix}_inj_seed{seed}.csv", index=False)
    clean = null[~null.star.isin(inj_stars)].Lambda.values
    for q_ in [0.99, 1.0]:
        thr = np.quantile(clean, q_) if q_ < 1 else clean.max()
        print(f"threshold = {'max' if q_ == 1 else f'{q_:.0%} quantile'} of clean field Lambda ({thr:.1f}): "
              f"completeness {np.mean(rec.Lambda > thr):.2f}  ({(rec.Lambda > thr).sum()}/{len(rec)})")
    return null, rec


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
