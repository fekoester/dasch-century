"""Censored matched-filter scan for episodic dimmings/brightenings, plus injection-recovery.

Given a fitted hierarchical model (plates calibrated), scan box events for each star i:
    mu_ip -> mu_ip + D * 1[t_p in [t0, t0+T)]
and compute the profile log-likelihood ratio
    Lambda_i = max_{t0, T, D} sum_{p in window} [ l_ip(mu_ip + D) - l_ip(mu_ip) ]
with the full row likelihood (good detections, CLOSE_TO_LIMITING rows, non-detections). D is on
a grid; window sums are differences of cumulative sums over time-sorted rows.

Injection: box dimmings added to good detections. Detections pushed past the limit are censored
the way the DASCH pipeline would censor them: CTL if within 0.5 mag of the limit, otherwise a
non-detection. Star-level parameters (a, b, s, beta, delta_{i,s}) are then refit with the plate
parameters frozen, so the null model can partly absorb the event, as it would in reality.

Usage: python -m dasch_century.events <table.parquet> <fit_prefix> [n_inj] [seed]
"""
import sys

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import hiermodel as hm

D_GRID = np.array([-1.5, -1.0, -0.6, -0.3, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
T_GRID = np.array([1, 2, 4, 6, 8, 12, 16, 20, 30, 40])
START_GRID = np.arange(1885.0, 1990.0, 0.5)
STAR_KEYS = ("a_dev", "b", "log_s", "beta", "dss")


def scan(p, d, N, years, use_censored=True):
    """use_censored=False is the detections-only ablation (censored rows contribute nothing)."""
    mu, var0 = hm.mu_sigma(p, d)
    l0 = np.asarray(hm.row_loglik(p, d, mu, var0))
    dl = np.stack([np.asarray(hm.row_loglik(p, d, mu + float(D), var0)) - l0 for D in D_GRID], 1)
    if not use_censored:
        dl[~np.asarray(d["good"])] = 0.0
    si = np.asarray(d["si"])
    order = np.lexsort((years, si))
    si_s, yr_s, dl_s = si[order], years[order], dl[order]
    bounds = np.searchsorted(si_s, np.arange(N + 1))
    out = np.zeros((N, 5))
    for i in range(N):
        a, b = bounds[i], bounds[i + 1]
        y = yr_s[a:b]
        C = np.vstack([np.zeros((1, len(D_GRID))), np.cumsum(dl_s[a:b], 0)])
        lo = np.searchsorted(y, START_GRID)                                    # nS
        hi = np.searchsorted(y, START_GRID[:, None] + T_GRID[None, :])         # nS x nT
        gain = C[hi] - C[lo][:, None, :]                                       # nS x nT x nD
        k = np.unravel_index(np.argmax(gain), gain.shape)
        out[i] = [gain[k], START_GRID[k[0]], T_GRID[k[1]], D_GRID[k[2]], b - a]
    return pd.DataFrame(out, columns=["Lambda", "t0", "T", "D", "nrows"])


def inject(df, stars, rng, depth_range=(1.0, 2.5), dur_range=(12, 20), year_range=(1895, 1975),
           Delta=0.0, w=0.0, log_uniform=False, shape="box"):
    """Dimmings into `stars` (boxes on the Liu 2026 grid by default). Returns modified copy and truth.

    Detection of the dimmed star follows the selection function of the fitted model:
    P(detected | m) = 1 - Phi((m - lim - Delta)/w), w = 0 being a hard cut at the limit.
    A detected point with m > lim - 0.5 is flagged CTL (censored at lim - 0.5), as in prep.py.
    Rows that were CTL before injection have no magnitude; m ~ U(lim - 0.5, lim) is drawn for them.
    Non-detections stay non-detections (a dimmed star is not easier to see).
    log_uniform: draw depth and duration log-uniformly in their ranges (for completeness curves).
    shape: the dimming is D * f(t) with f from profile(): box, ramp (fade over T, then stays faded),
    asym (sawtooth: ingress 0.1 T, egress 0.9 T) or periodic (eclipses of width 0.1 T every T years,
    over the whole archive). Rows with f > 0.01 are modified."""
    df = df.copy()
    truth = []

    def detected(m, lim):
        if w <= 0:
            return m <= lim
        return rng.uniform(size=len(m)) > norm.cdf((m - lim - Delta) / w)

    for s in stars:
        if log_uniform:
            D, T = np.exp(rng.uniform(*np.log(depth_range))), np.exp(rng.uniform(*np.log(dur_range)))
        else:
            D, T = rng.uniform(*depth_range), rng.uniform(*dur_range)
        t0 = rng.uniform(year_range[0], year_range[1] - T)
        star = (df.star == s).values
        f = np.zeros(len(df))
        f[star] = profile(df.year.values[star], shape, t0, T)
        sel = pd.Series(f > 0.01, index=df.index)
        good = sel & (df.cens == 0)
        ctl = sel & (df.cens == 1) & np.isclose(df.L, df.limiting_mag_local - hm.CTL_MARGIN)
        idx = np.concatenate([df.index[good], df.index[ctl]])
        lim = df.loc[idx, "limiting_mag_local"].values
        m_old = np.concatenate([df.loc[good, "m"].values,
                                df.loc[ctl, "limiting_mag_local"].values - hm.CTL_MARGIN * rng.uniform(size=int(ctl.sum()))])
        m_new = m_old + D * f[df.index.get_indexer(idx)]
        det = detected(m_new, lim)
        is_ctl = det & (m_new > lim - hm.CTL_MARGIN)
        is_good = det & ~is_ctl
        is_nd = ~det
        df.loc[idx[is_good], "m"] = m_new[is_good]
        df.loc[idx[~is_good], ["m", "err"]] = np.nan
        df.loc[idx[~is_good], "cens"] = 1
        df.loc[idx[is_ctl], "L"] = lim[is_ctl] - hm.CTL_MARGIN
        df.loc[idx[is_nd], "L"] = lim[is_nd]
        truth.append(dict(star=s, shape=shape, D_true=D, T_true=T, t0_true=t0, n_in=int(sel.sum()),
                          n_good_in=int(good.sum()), n_good_core=int((good & (f > 0.5)).sum()), n_ctl_in=int(ctl.sum()), n_good_after=int(is_good.sum()),
                          n_ctl_after=int(is_ctl.sum()), n_nd_new=int(is_nd.sum())))
    return df, pd.DataFrame(truth)


def profile(t, shape, t0, T):
    """Dimming profile f(t) in [0, 1] (depth fraction)."""
    x = (t - t0) / T
    if shape == "box":
        return ((x >= 0) & (x < 1)).astype(float)
    if shape == "ramp":
        return np.clip(x, 0, 1)
    if shape == "asym":
        return np.where((x >= 0) & (x < 0.1), x / 0.1, np.where((x >= 0.1) & (x < 1), (1 - x) / 0.9, 0.0))
    if shape == "periodic":
        ph = np.mod(t - t0, T) / T
        return (ph < 0.1).astype(float)
    raise ValueError(shape)


def selection(p):
    """Detection-threshold offset and width of a fitted model, for inject()."""
    return dict(Delta=float(p["Delta"]), w=float(np.exp(p["log_w"])))


def load_fit(prefix, table):
    df = hm.select_rows(pd.read_parquet(table))
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    return df, d, meta, p


def main(table, prefix, n_inj=80, seed=0):
    df, d, meta, p = load_fit(prefix, table)
    print("scanning null field ...", flush=True)
    null = scan(p, d, meta["N"], df.year.values)
    null["star"] = meta["stars"]
    null.to_csv(f"{prefix}_scan_null.csv", index=False)
    print(null.Lambda.describe().round(2).to_string(), flush=True)

    rng = np.random.default_rng(seed)
    inj_stars = rng.choice(meta["stars"], size=min(n_inj, meta["N"]), replace=False)
    dfi, truth = inject(df, inj_stars, rng, **selection(p))
    di, mi = hm.build_data(dfi)
    assert (mi["stars"] == meta["stars"]).all() and (mi["plates"] == meta["plates"]).all()
    print(f"refitting star-level parameters with {len(inj_stars)} injected stars (plates frozen) ...", flush=True)
    p2 = hm.fit(p, di, mi["scale"], iters=400, only=STAR_KEYS, verbose=False)
    sc = scan(p2, di, mi["N"], dfi.year.values)
    sc["star"] = mi["stars"]
    sc_det = scan(p2, di, mi["N"], dfi.year.values, use_censored=False)
    sc["Lambda_detonly"] = sc_det.Lambda.values
    rec = truth.merge(sc, on="star")
    rec.to_csv(f"{prefix}_inj_seed{seed}.csv", index=False)
    clean = sc[~sc.star.isin(inj_stars)]
    for col, label in [("Lambda", "full censored likelihood"), ("Lambda_detonly", "detections only")]:
        for q in [0.95, 0.99, 1.0]:
            thr = np.quantile(clean[col].values, q)
            hit = rec[col] > thr
            print(f"[{label:24s}] threshold = {q:.0%} quantile of non-injected ({thr:7.1f}): "
                  f"completeness {hit.mean():.2f} ({hit.sum()}/{len(rec)})")
    return null, rec


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], *(int(x) for x in a[2:4]))
