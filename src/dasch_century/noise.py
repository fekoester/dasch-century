"""Temporal structure of the per-star residuals ("drift"): the correlated noise the per-row likelihood ignores.

For good detections the residual is r_ip = m_ip - mu_ip (the fitted null model, plates frozen), clipped at 3 sigma.
Night means rbar_{i,n} are formed per star. The lagged covariance

    C(dt) = < rbar_{i,n} rbar_{i,n'} >_{n != n', |t_n - t_n'| ~ dt}

is estimated exactly on a 0.1-yr grid with FFT cross-correlations of the binned night sums of every star.
Pairs of plates from the same night are left out of C. They are what the night-clustered sandwich covers in joint.py.
A two-component exponential kernel is then fitted,

    k(dt) = A_s exp(-dt / l_s) + A_l exp(-dt / l_l),

with the short component standing for season-scale correlation and the long one for decade-scale drift.

Usage: python -m dasch_century.noise <table.parquet> <fit_prefix>
"""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from . import events as ev
from . import hiermodel as hm

DT_BIN = 0.1           # yr
MAX_LAG = 40.0         # yr, for the fit


def night_residuals(df, d, p):
    mu, var0 = (np.asarray(x) for x in hm.mu_sigma(p, d))
    g = np.asarray(d["good"])
    s = np.sqrt(np.asarray(d["e"]) ** 2 + var0)
    r = np.clip(np.asarray(d["m"]) - mu, -3 * s, 3 * s)
    star = np.asarray(d["si"])[g]
    night = np.floor(df.year.values * 365.25).astype(np.int64)[g]
    key = star * 10 ** 7 + (night - night.min())
    u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    sr = np.bincount(inv, r[g])
    sr2 = np.bincount(inv, r[g] ** 2)
    yr = np.bincount(inv, df.year.values[g]) / n
    nstar = u // 10 ** 7
    # within-night covariance between distinct plates, and per-row variance
    within = np.sum(sr ** 2 - sr2) / np.sum(n * (n - 1))
    rowvar = np.mean(r[g] ** 2)
    return dict(star=nstar, year=yr, mean=sr / n, n=n, within=within, rowvar=rowvar)


def lagged_covariance(nr):
    """C(lag) on a DT_BIN grid from night means, same-night pairs excluded (each night is one entry)."""
    y0 = np.floor(nr["year"].min())
    nb = int(np.ceil((nr["year"].max() - y0) / DT_BIN)) + 1
    L = 1 << int(np.ceil(np.log2(2 * nb)))
    num = np.zeros(nb)
    den = np.zeros(nb)
    for i in np.unique(nr["star"]):
        k = nr["star"] == i
        b = ((nr["year"][k] - y0) / DT_BIN).astype(int)
        S = np.bincount(b, nr["mean"][k], minlength=nb)
        Q = np.bincount(b, nr["mean"][k] ** 2, minlength=nb)
        C = np.bincount(b, minlength=nb).astype(float)
        fs, fc = np.fft.rfft(S, L), np.fft.rfft(C, L)
        ac = np.fft.irfft(fs * np.conj(fs), L)[:nb]
        cc = np.fft.irfft(fc * np.conj(fc), L)[:nb]
        ac[0] -= Q.sum()          # remove n == n' (self) pairs
        cc[0] -= C.sum()
        num += ac
        den += cc
    lag = np.arange(nb) * DT_BIN
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = num / den
    return lag, cov, den


def kernel(dt, A_s, l_s, A_l, l_l):
    dt = np.abs(dt)
    return A_s * np.exp(-dt / l_s) + A_l * np.exp(-dt / l_l)


def fit_kernel(lag, cov, npair):
    ok = (lag <= MAX_LAG) & (npair > 100) & np.isfinite(cov)
    lg, cv = lag[ok], cov[ok]
    w = np.sqrt(npair[ok]) / np.sqrt(npair[ok]).max()

    def res(q):
        return w * (kernel(lg, *np.exp(q)) - cv) / np.abs(cv[:5]).mean()

    q0 = np.log([max(cv[0], 1e-5), 0.5, max(cv[0] / 3, 1e-5), 10.0])
    sol = least_squares(res, q0, bounds=(np.log([1e-7, 0.02, 1e-7, 0.5]), np.log([1, 10, 1, 200])))
    A_s, l_s, A_l, l_l = np.exp(sol.x)
    return dict(A_s=A_s, l_s=l_s, A_l=A_l, l_l=l_l)


def drift_variance(c, year, night, kp):
    """Var(sum_r c_r X(t_r)) for a drift process X with kernel kp, pairs within one night excluded
    (those are in the sandwich). c: (R,) linear response of D-hat to a per-row magnitude shift."""
    if not np.any(c):
        return 0.0
    y0 = np.floor(year.min())
    b = ((year - y0) / DT_BIN).astype(int)
    nb = b.max() + 1
    Cb = np.bincount(b, c, minlength=nb)
    lags = np.arange(nb) * DT_BIN
    kv = kernel(lags, **kp)
    L = 1 << int(np.ceil(np.log2(2 * nb)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(Cb, L)) ** 2, L)[:nb]      # sum_{b,b'} Cb Cb' at lag |b-b'|
    tot = kv[0] * ac[0] + 2 * np.sum(kv[1:] * ac[1:])
    _, inv = np.unique(night, return_inverse=True)
    same = np.sum(np.bincount(inv, c) ** 2)                          # same-night pairs incl. self
    return max(tot - kv[0] * same, 0.0)


def main(table, prefix):
    df, d, meta, p = ev.load_fit(prefix, table)
    return main_from(df, d, p, prefix)


def main_from(df, d, p, prefix):
    nr = night_residuals(df, d, p)
    lag, cov, npair = lagged_covariance(nr)
    kp = fit_kernel(lag, cov, npair)
    print(f"per-row residual variance {nr['rowvar']:.5f} mag^2; within-night covariance {nr['within']:.5f} mag^2")
    for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)]:
        k = (lag >= lo) & (lag < hi) & (npair > 0)
        print(f"lag {lo:5.1f}-{hi:5.1f} yr: C = {np.sum(cov[k] * npair[k]) / npair[k].sum():+.5f} mag^2"
              f"   (kernel {np.mean(kernel(lag[k], **kp)):+.5f}, pairs {npair[k].sum():.2e})")
    print("kernel:", {k: round(float(v), 5) for k, v in kp.items()})
    kp["within_night"] = float(nr["within"])
    kp["rowvar"] = float(nr["rowvar"])
    with open(f"{prefix}_noise.json", "w") as f:
        json.dump({k: float(v) for k, v in kp.items()}, f, indent=1)
    np.savez(f"{prefix}_noise_cov.npz", lag=lag, cov=cov, npair=npair)
    return kp


if __name__ == "__main__":
    main(*sys.argv[1:3])
