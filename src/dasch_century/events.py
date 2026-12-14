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


def inject(df, stars, rng, depth_range=(1.0, 2.5), dur_range=(12, 20), year_range=(1895, 1975)):
    """Box dimmings into `stars` (Liu 2026 grid by default). Returns modified copy and truth."""
    df = df.copy()
    truth = []
    for s in stars:
        D, T = rng.uniform(*depth_range), rng.uniform(*dur_range)
        t0 = rng.uniform(year_range[0], year_range[1] - T)
        sel = (df.star == s) & (df.year >= t0) & (df.year < t0 + T)
        good = sel & (df.cens == 0)
        m_new = df.loc[good, "m"] + D
        lim = df.loc[good, "limiting_mag_local"]
        now_cens = m_new > lim - hm.CTL_MARGIN
        idx_c = m_new.index[now_cens]
        df.loc[idx_c, "cens"] = 1
        # beyond the limit -> non-detection (L = lim); within 0.5 mag -> CTL (L = lim - 0.5)
        df.loc[idx_c, "L"] = np.where(m_new[now_cens] > lim[now_cens], lim[now_cens],
                                      lim[now_cens] - hm.CTL_MARGIN)
        df.loc[idx_c, ["m", "err"]] = np.nan
        df.loc[m_new.index[~now_cens], "m"] = m_new[~now_cens]
        truth.append(dict(star=s, D_true=D, T_true=T, t0_true=t0, n_in=int(sel.sum()),
                          n_good_in=int(good.sum()), n_cens_new=int(now_cens.sum())))
    return df, pd.DataFrame(truth)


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
    dfi, truth = inject(df, inj_stars, rng)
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
