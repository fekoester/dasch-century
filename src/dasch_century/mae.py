"""Likelihood-native masked autoencoder for calibrated, censored DASCH light curves.

The hierarchical model (hiermodel.py) gives, for every (star i, plate p) row, a calibrated null prediction
mu0_ip = a_i + b_i tau_p + delta_{i,s} + P_ip, its variance var0_ip = s_i^2 + v_p^2, a dropout logit eta_ip and
the selection globals (Delta, w, eps). The MAE learns the star's deviation from that null, x_i(t), as a
stochastic process. Plate systematics are conditioned on, not learned.

Tokens. The century is cut into NB = 210 half-year bins. Rows in a bin are embedded one by one
(phi: outcome one-hot, residual m - mu0, plate depth lim - mu0, errors, dropout probability, position in bin)
and mean-pooled (a set encoder: plates in a bin are unordered and their number varies from 0 to hundreds).
Empty bins get a learned token. A global token carries star-level features. A pre-LN transformer runs over
[CLS, bins].

Masking. Contiguous spans of bins (0.5-20 yr, log-uniform lengths) until MASK_FRAC of the non-empty bins are
hidden. The encoder sees a learned mask token there. Spans, not scattered bins, because the targets of interest
(dimming episodes, slow drifts) last years.

Decoder and loss. For each masked bin b the head predicts (o_b, u_b, w_b): the bin's brightness offset is
x_b ~ N(o_b, u_b^2), shared by all its rows, plus within-bin jitter w_b (fast variability inside half a year). The
predictive of the bin's rows integrates the shared latent exactly with Gauss-Hermite quadrature:

    log p(rows_b | context) = log sum_k (w_k / sqrt(pi)) prod_{r in b} p(y_r | mu0_r + o_b + sqrt(2) u_b z_k,
                                                                     var0_r + w_b^2)

where p(y_r | .) is the censored per-row likelihood of hiermodel.row_terms (good: t5 x detection probability;
near-limit: interval-censored + false match; non-detection: dropout + Phi). The loss is the negative log
predictive per masked row. The null model is the special case o = u = w = 0, so the masked-row NLL of the MAE minus
that of the null is a direct measure, in nats per plate, of how much the context predicts beyond the
calibrated null.

Usage:
  python -m dasch_century.mae build <table.parquet> <fit_prefix>         -> <fit_prefix>_mae.npz
  python -m dasch_century.mae train <out_prefix> <field_mae.npz>... [--steps N] [--val-fields i,j]
                                       -> <out_prefix>_params.pkl, _log.csv, _val.csv
  python -m dasch_century.mae analyze <out_prefix> <field_mae.npz>... --kernels <noise.json>... [--val-fields i,j]
                                       -> _analysis.csv (MAE vs GP baselines vs null per val star), _embeddings.npz
"""
import json
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from . import hiermodel as hm


T_LO, BIN, NB = 1885.0, 0.5, 210
N_FEAT, N_STAR = 9, 7
GH_K = 12
MASK_FRAC = 0.35
SPAN_MIN, SPAN_MAX = 1, 40           # bins
BUCKETS = (1024, 2048, 4096, 8192, 16384)
CFG = dict(d=64, heads=4, layers=4, mlp=4, n_fourier=16)


# ==============================================================================================
# data
def build_field(table, prefix):
    """Per-row inputs and likelihood ingredients for one fitted field, flat with per-star offsets."""
    df = hm.select_rows(pd.read_parquet(table))
    d, meta = hm.build_data(df)
    raw = np.load(f"{prefix}_params.npz")
    p = {k: jnp.asarray(raw[k]) for k in raw.files}
    mu0, var0 = (np.asarray(x) for x in hm.mu_sigma(p, d))
    eta = np.asarray(hm.dropout_logits(p, d))
    a, b = (np.asarray(x) for x in hm.constrained(p, d))
    si = np.asarray(d["si"])
    order = np.lexsort((df.year.values, si))
    off = np.concatenate([[0], np.cumsum(np.bincount(si, minlength=meta["N"]))])
    rows = dict(year=df.year.values, mu0=mu0, var0=var0, eta=eta, m=np.asarray(d["m"]), e=np.asarray(d["e"]),
                good=np.asarray(d["good"]), ctl=np.asarray(d["ctl"]), lim=np.asarray(d["lim"]))
    rows = {k: v[order] for k, v in rows.items()}
    lim_med = pd.Series(rows["lim"]).groupby(si[order]).median().values
    star = dict(a=a, b=b, refmag=meta["refmag"], color=meta["color"], log_s=np.asarray(p["log_s"]),
                beta=np.asarray(p["beta"]), lim_med=lim_med)
    glob = np.array([float(p["Delta"]), float(p["log_w"]), float(jax.nn.log_sigmoid(p["epsc_logit"]))])
    out = dict(off=off, stars=meta["stars"].astype(str), glob=glob,
               **{f"r_{k}": v for k, v in rows.items()}, **{f"s_{k}": v for k, v in star.items()})
    np.savez(f"{prefix}_mae.npz", **out)
    print(f"{prefix}_mae.npz: {meta['N']} stars, {off[-1]} rows")
    return out


class Data:
    """Several fields concatenated; star j of the dataset knows its field (for the selection globals)."""

    def __init__(self, paths):
        parts = [dict(np.load(p, allow_pickle=False)) for p in paths]
        self.rows = {k: np.concatenate([q[k] for q in parts]) for k in parts[0] if k.startswith("r_")}
        self.star = {k: np.concatenate([q[k] for q in parts]) for k in parts[0] if k.startswith("s_")}
        offs, base = [], 0
        for q in parts:
            offs.append(q["off"][:-1] + base)
            base += q["off"][-1]
        self.start = np.concatenate(offs)
        self.n = np.concatenate([np.diff(q["off"]) for q in parts])
        self.glob = np.concatenate([np.repeat(q["glob"][None], len(q["off"]) - 1, 0) for q in parts])
        self.names = np.concatenate([np.char.add(f"{k}:", q["stars"]) for k, q in enumerate(parts)])
        self.field = np.concatenate([np.full(len(q["off"]) - 1, k) for k, q in enumerate(parts)])
        self.N = len(self.n)
        self.bin_of_row = np.clip(((self.rows["r_year"] - T_LO) / BIN).astype(int), 0, NB - 1)

    def star_features(self, idx):
        s = self.star
        return np.column_stack([
            s["s_a"][idx] - s["s_lim_med"][idx],          # brightness relative to the typical plate limit
            (s["s_refmag"][idx] - 12.0) / 2.0,
            s["s_color"][idx],
            s["s_log_s"][idx] / 2.0,
            np.clip(s["s_b"][idx] * 10.0, -3, 3),          # secular slope, mag/century x 10
            s["s_beta"][idx] / 2.0,
            np.log(self.n[idx]) / 8.0,
        ]).astype(np.float32)

    def batch(self, idx):
        """Padded (B, R) arrays for stars idx; R is the smallest bucket that fits."""
        R = next(b for b in BUCKETS if b >= self.n[idx].max())
        B = len(idx)
        out = {k: np.zeros((B, R), np.float32) for k in
               ("mu0", "var0", "eta", "m", "e", "lim", "year")}
        out.update(good=np.zeros((B, R), bool), ctl=np.zeros((B, R), bool), valid=np.zeros((B, R), bool),
                   bin=np.zeros((B, R), np.int32))
        for j, i in enumerate(idx):
            sl = slice(self.start[i], self.start[i] + self.n[i])
            n = self.n[i]
            for k in ("mu0", "var0", "eta", "m", "e", "lim", "year", "good", "ctl"):
                out[k][j, :n] = self.rows["r_" + k][sl]
            out["bin"][j, :n] = self.bin_of_row[sl]
            out["valid"][j, :n] = True
        out["lim"][~out["valid"]] = -99.0
        out["star"] = self.star_features(idx)
        out["glob"] = self.glob[idx].astype(np.float32)
        return out


def row_features(bt):
    good, ctl, valid = bt["good"], bt["ctl"], bt["valid"]
    nd = valid & ~good & ~ctl
    y = jnp.where(good, jnp.clip(bt["m"] - bt["mu0"], -4.0, 4.0), 0.0)
    depth = jnp.clip(bt["lim"] - bt["mu0"], -4.0, 6.0)
    le = jnp.where(good, jnp.log(bt["e"]), 0.0)
    ls = 0.5 * jnp.log(bt["var0"] + 1e-6)
    pdrop = jax.nn.sigmoid(bt["eta"])
    dt = (bt["year"] - (T_LO + BIN * (bt["bin"] + 0.5))) / BIN
    f = jnp.stack([good, ctl, nd, y, depth / 2.0, le, ls, pdrop, dt], -1).astype(jnp.float32)
    return f * valid[..., None]


def span_mask(rng, nonempty):
    """(NB,) bool: contiguous spans of log-uniform length until MASK_FRAC of the non-empty bins are hidden."""
    target = max(1, int(round(MASK_FRAC * nonempty.sum())))
    m = np.zeros(NB, bool)
    cand = np.flatnonzero(nonempty)
    for _ in range(100):
        if (m & nonempty).sum() >= target:
            break
        L = int(np.exp(rng.uniform(np.log(SPAN_MIN), np.log(SPAN_MAX + 1))))
        c = rng.choice(cand)
        lo = max(0, c - rng.integers(0, L))
        m[lo:lo + L] = True
    return m


def masks_for(data, idx, rng):
    out = np.zeros((len(idx), NB), bool)
    for j, i in enumerate(idx):
        ne = np.bincount(data.bin_of_row[data.start[i]:data.start[i] + data.n[i]], minlength=NB) > 0
        out[j] = span_mask(rng, ne)
    return out


# ==============================================================================================
# model
def init_params(key, cfg=CFG):
    d, L, h = cfg["d"], cfg["layers"], cfg["mlp"] * cfg["d"]
    ks = iter(jax.random.split(key, 16 + 8 * L))

    def lin(i, o, scale=1.0):
        return dict(W=jax.random.normal(next(ks), (i, o)) * scale / np.sqrt(i), b=jnp.zeros(o))

    def ln():
        return dict(g=jnp.ones(d), b=jnp.zeros(d))

    p = dict(phi1=lin(N_FEAT, d), phi2=lin(d, d), bin_in=lin(d + 1, d), star_in=lin(N_STAR, d),
             time=lin(2 * cfg["n_fourier"], d), emb_empty=jnp.zeros(d), emb_mask=jax.random.normal(next(ks), (d,)) * 0.02,
             layers=[dict(ln1=ln(), qkv=lin(d, 3 * d), o=lin(d, d, 0.5), ln2=ln(), f1=lin(d, h), f2=lin(h, d, 0.5))
                     for _ in range(L)],
             ln_f=ln(), head=lin(d, 3, 0.1))
    p["head"]["b"] = jnp.array([0.0, -2.0, -3.0])     # start near the null: o=0, small u and w
    return p


def _lin(p, x):
    return x @ p["W"] + p["b"]


def _ln(p, x):
    mu = x.mean(-1, keepdims=True)
    v = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(v + 1e-5) * p["g"] + p["b"]


def _attn(p, x, heads):
    B, T, d = x.shape
    q, k, v = jnp.split(_lin(p["qkv"], x), 3, -1)
    sh = lambda z: z.reshape(B, T, heads, d // heads).transpose(0, 2, 1, 3)
    q, k, v = sh(q), sh(k), sh(v)
    a = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // heads), -1)
    return _lin(p["o"], (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d))


def time_features(n_fourier):
    t = T_LO + BIN * (np.arange(NB) + 0.5)
    periods = np.geomspace(1.0, 250.0, n_fourier)
    ang = 2 * np.pi * (t[:, None] - 1940.0) / periods[None]
    return jnp.asarray(np.concatenate([np.sin(ang), np.cos(ang)], 1), jnp.float32)


def encode(params, bt, binmask, cfg=CFG):
    """Returns (B, NB, d) bin states and (B, d) star state. binmask: (B, NB) True = hidden."""
    B, R = bt["valid"].shape
    d = cfg["d"]
    hidden_row = jnp.take_along_axis(binmask, bt["bin"], 1)
    vis = bt["valid"] & ~hidden_row
    f = row_features(bt)
    h = jax.nn.gelu(_lin(params["phi1"], f))
    h = jax.nn.gelu(_lin(params["phi2"], h)) * vis[..., None]
    seg = (jnp.arange(B)[:, None] * NB + bt["bin"]).reshape(-1)
    S = jax.ops.segment_sum(h.reshape(-1, d), seg, num_segments=B * NB).reshape(B, NB, d)
    n = jax.ops.segment_sum(vis.reshape(-1).astype(jnp.float32), seg, num_segments=B * NB).reshape(B, NB)
    tok = _lin(params["bin_in"], jnp.concatenate([S / jnp.maximum(n, 1)[..., None], jnp.log1p(n)[..., None]], -1))
    tok = jnp.where((n > 0)[..., None], tok, params["emb_empty"])
    tok = jnp.where(binmask[..., None], params["emb_mask"], tok)
    tok = tok + _lin(params["time"], time_features(cfg["n_fourier"]))[None]
    cls = _lin(params["star_in"], bt["star"])[:, None]
    x = jnp.concatenate([cls, tok], 1)
    for lp in params["layers"]:
        x = x + _attn(lp, _ln(lp["ln1"], x), cfg["heads"])
        x = x + _lin(lp["f2"], jax.nn.gelu(_lin(lp["f1"], _ln(lp["ln2"], x))))
    x = _ln(params["ln_f"], x)
    return x[:, 1:], x[:, 0]


def predict(params, bt, binmask, cfg=CFG):
    zb, zs = encode(params, bt, binmask, cfg)
    o, ru, rw = jnp.moveaxis(_lin(params["head"], zb), -1, 0)
    return o, jax.nn.softplus(ru) + 0.005, jax.nn.softplus(rw), zs


GH_Z, GH_W = (jnp.asarray(v, jnp.float32) for v in np.polynomial.hermite.hermgauss(GH_K))


def bin_logpred(bt, o, u, w, target_bins):
    """log p(rows_b | o_b, u_b, w_b) for every bin, by Gauss-Hermite over the shared offset. Returns
    (B, NB) log predictive and (B, NB) row counts, restricted to rows in target_bins."""
    B, R = bt["valid"].shape
    Delta, log_w, log_epsc = bt["glob"][:, 0:1, None], bt["glob"][:, 1:2, None], bt["glob"][:, 2:3, None]
    tgt = bt["valid"] & jnp.take_along_axis(target_bins, bt["bin"], 1)
    ob, ub, wb = (jnp.take_along_axis(v, bt["bin"], 1) for v in (o, u, w))
    shift = ob[..., None] + np.sqrt(2.0) * ub[..., None] * GH_Z               # (B, R, K)
    ll = hm.row_terms(bt["mu0"][..., None] + shift, (bt["var0"] + wb ** 2)[..., None], bt["eta"][..., None],
                      bt["m"][..., None], bt["e"][..., None], bt["good"][..., None], bt["ctl"][..., None],
                      bt["lim"][..., None], Delta, log_w, log_epsc)
    ll = jnp.where(tgt[..., None], ll, 0.0)
    seg = (jnp.arange(B)[:, None] * NB + bt["bin"]).reshape(-1)
    Lk = jax.ops.segment_sum(ll.reshape(-1, GH_K), seg, num_segments=B * NB).reshape(B, NB, GH_K)
    lp = jax.scipy.special.logsumexp(Lk + jnp.log(GH_W / np.sqrt(np.pi)), -1)
    n = jax.ops.segment_sum(tgt.reshape(-1).astype(jnp.float32), seg, num_segments=B * NB).reshape(B, NB)
    return jnp.where(n > 0, lp, 0.0), n


def null_logpred(bt, target_bins):
    """The calibrated null (o = u = w = 0): sum of row log-likelihoods per bin."""
    B = bt["valid"].shape[0]
    z = jnp.zeros((B, NB))
    Delta, log_w, log_epsc = bt["glob"][:, 0:1], bt["glob"][:, 1:2], bt["glob"][:, 2:3]
    tgt = bt["valid"] & jnp.take_along_axis(target_bins, bt["bin"], 1)
    ll = hm.row_terms(bt["mu0"], bt["var0"], bt["eta"], bt["m"], bt["e"], bt["good"], bt["ctl"], bt["lim"],
                      Delta, log_w, log_epsc)
    seg = (jnp.arange(B)[:, None] * NB + bt["bin"]).reshape(-1)
    lp = jax.ops.segment_sum(jnp.where(tgt, ll, 0.0).reshape(-1), seg, num_segments=B * NB).reshape(B, NB)
    return lp + z


def loss_fn(params, bt, binmask):
    o, u, w, _ = predict(params, bt, binmask)
    lp, n = bin_logpred(bt, o, u, w, binmask)
    return -lp.sum() / jnp.maximum(n.sum(), 1.0)


# ==============================================================================================
# training
def save_params(params, path):
    with open(path, "wb") as f:
        pickle.dump({"cfg": CFG, "params": jax.device_get(params)}, f)


def load_params(path):
    with open(path, "rb") as f:
        return pickle.load(f)["params"]


def split(data, frac_val=0.15, seed=0, val_fields=None):
    """Random star split, or whole held-out fields (val_fields: field indices) when given."""
    if val_fields:
        va = np.isin(data.field, list(val_fields))
        return np.flatnonzero(~va), np.flatnonzero(va)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(data.N)
    nv = int(frac_val * data.N)
    return np.sort(perm[nv:]), np.sort(perm[:nv])


def batches(data, idx, B, rng):
    """Batches of stars with similar row counts (same bucket)."""
    idx = idx[np.argsort(data.n[idx] + rng.uniform(0, 300, len(idx)))]
    bs = [idx[i:i + B] for i in range(0, len(idx), B)]
    rng.shuffle(bs)
    return bs


def fixed_masks(data, idx, seed=123):
    return masks_for(data, idx, np.random.default_rng(seed))


def evaluate(params, data, idx, B=16, seed=123):
    """Masked-row NLL of the MAE and of the null on fixed masks; per-star arrays."""
    masks = fixed_masks(data, idx, seed)
    out = []
    for s in range(0, len(idx), B):
        bi = idx[s:s + B]
        bt = {k: jnp.asarray(v) for k, v in data.batch(bi).items()}
        lp, n, lp0 = _eval_step(params, bt, jnp.asarray(masks[s:s + B]))
        out.append(np.column_stack([bi, np.asarray(lp.sum(1)), np.asarray(lp0.sum(1)), np.asarray(n.sum(1))]))
    r = np.concatenate(out)
    return pd.DataFrame(dict(star=r[:, 0].astype(int), lp_mae=r[:, 1], lp_null=r[:, 2], n_masked=r[:, 3]))


# ----------------------------------------------------------------------------------------------
# GP baseline: the linear-Gaussian predictor with the empirically fitted drift kernel (noise.py)
X_GRID = jnp.linspace(-4.0, 6.0, 201)


@jax.jit
def _bin_offset_posterior(bt, visible_bins):
    """Per visible bin: mean and variance of the shared offset x_b under a flat prior on X_GRID, using the
    full censored likelihood of the bin's rows (so bins with only non-detections give one-sided posteriors)."""
    B, R = bt["valid"].shape
    Delta, log_w, log_epsc = bt["glob"][:, 0:1, None], bt["glob"][:, 1:2, None], bt["glob"][:, 2:3, None]
    use = bt["valid"] & jnp.take_along_axis(visible_bins, bt["bin"], 1)
    seg = (jnp.arange(B)[:, None] * NB + bt["bin"]).reshape(-1)

    def chunk(xs):
        ll = hm.row_terms(bt["mu0"][..., None] + xs, bt["var0"][..., None], bt["eta"][..., None],
                          bt["m"][..., None], bt["e"][..., None], bt["good"][..., None], bt["ctl"][..., None],
                          bt["lim"][..., None], Delta, log_w, log_epsc)
        ll = jnp.where(use[..., None], ll, 0.0)
        return jax.ops.segment_sum(ll.reshape(-1, xs.shape[0]), seg, num_segments=B * NB)

    L = jnp.concatenate([chunk(X_GRID[i:i + 67]) for i in range(0, 201, 67)], 1).reshape(B, NB, -1)
    p = jax.nn.softmax(L, -1)
    m = (p * X_GRID).sum(-1)
    v = (p * (X_GRID - m[..., None]) ** 2).sum(-1) + (X_GRID[1] - X_GRID[0]) ** 2 / 12
    n = jax.ops.segment_sum(use.reshape(-1).astype(jnp.float32), seg, num_segments=B * NB).reshape(B, NB)
    return m, v, n


GP_A = np.geomspace(1e-5, 0.3, 14)                      # mag^2, per-star REML grid
GP_L = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])  # yr
_TB = T_LO + BIN * (np.arange(NB) + 0.5)
_DT = np.abs(_TB[:, None] - _TB[None, :])


def _gp_level(Ko, y, level=False):
    """Cholesky pieces for a GP on y. level=True: unknown constant level with a flat prior
    (universal kriging; REML evidence); level=False: zero mean, i.e. the null's a_i + b_i t (ML evidence)."""
    L = np.linalg.cholesky(Ko)
    sol = lambda r: np.linalg.solve(L.T, np.linalg.solve(L, r))
    one = np.ones(len(y))
    Ki_y, Ki_1 = sol(y), sol(one)
    h = one @ Ki_1
    beta = (one @ Ki_y) / h if level else 0.0
    Ki_r = Ki_y - beta * Ki_1
    ev = -0.5 * (y - beta) @ Ki_r - np.log(np.diag(L)).sum() - (0.5 * np.log(h) if level else 0.0)
    return beta, Ki_r, Ki_1, h, sol, ev


def _gp_one(m, v, obs, K, level=False):
    """GP prediction at all bins from the visible bins (R&W eq. 2.42 for the level term)."""
    Ko = K[np.ix_(obs, obs)] + np.diag(v[obs])
    beta, Ki_r, Ki_1, h, sol, ev = _gp_level(Ko, m[obs], level)
    Ks = K[:, obs]
    o = beta + Ks @ Ki_r
    var = np.diag(K) - np.einsum("ij,ji->i", Ks, sol(Ks.T))
    if level:
        var = var + (1.0 - Ks @ Ki_1) ** 2 / h
    return o, np.sqrt(np.clip(var, 1e-8, None)), ev


def gp_predict(m, v, n, binmask, kp=None, level=False):
    """GP regression of bin offsets from visible non-empty bins to every bin, on top of the null.
    kp given: field kernel, short component only, k = A_s exp(-dt/l_s). The near-constant long component
    (l_l = 200 yr) is the per-star offset that a_i already absorbs (it only inflated the predictive variance).
    kp None: per-star kernel A exp(-dt/l) with (A, l) chosen by maximum evidence on the visible bins; the grid
    reaches A = 1e-5 mag^2, so the null is (almost) nested. level: also fit a free constant level."""
    o, u = np.zeros(binmask.shape), np.zeros(binmask.shape)
    for j in range(binmask.shape[0]):
        obs = (~binmask[j]) & (n[j] > 0)
        if obs.sum() < 3:
            u[j] = 1e-3
            continue
        if kp is not None:
            o[j], u[j], _ = _gp_one(m[j], v[j], obs, kp["A_s"] * np.exp(-_DT / kp["l_s"]), level)
            continue
        best = None
        for l_ in GP_L:
            E = np.exp(-_DT / l_)
            for A in GP_A:
                Ko = A * E[np.ix_(obs, obs)] + np.diag(v[j, obs])
                reml = _gp_level(Ko, m[j, obs], level)[-1]
                if best is None or reml > best[0]:
                    best = (reml, A, l_)
        o[j], u[j], _ = _gp_one(m[j], v[j], obs, best[1] * np.exp(-_DT / best[2]), level)
    return o, u


def evaluate_gp(data, idx, kps, B=16, seed=123):
    """Masked-row log predictive of two GP baselines on the same fixed masks as evaluate():
    lp_gp (field drift kernel, short component + free level) and lp_gpml (per-star REML kernel)."""
    masks = fixed_masks(data, idx, seed)
    out = []
    for s in range(0, len(idx), B):
        bi = idx[s:s + B]
        bt = {k: jnp.asarray(v) for k, v in data.batch(bi).items()}
        mk = masks[s:s + B]
        m, v, n = (np.asarray(x, np.float64) for x in _bin_offset_posterior(bt, jnp.asarray(~mk)))
        res = [bi]
        for mode in ("field", "ml"):
            o, u = np.zeros_like(m), np.zeros_like(m)
            for f in np.unique(data.field[bi]):
                k = data.field[bi] == f
                o[k], u[k] = gp_predict(m[k], v[k], n[k], mk[k], kps[int(f)] if mode == "field" else None)
            lp, nm = bin_logpred(bt, jnp.asarray(o, jnp.float32), jnp.asarray(u + 1e-3, jnp.float32),
                                 jnp.zeros((len(bi), NB)), jnp.asarray(mk))
            res.append(np.asarray(lp.sum(1)))
        res.append(np.asarray(nm.sum(1)))
        out.append(np.column_stack(res))
    r = np.concatenate(out)
    return pd.DataFrame(dict(star=r[:, 0].astype(int), lp_gp=r[:, 1], lp_gpml=r[:, 2], n_masked=r[:, 3]))


@jax.jit
def _eval_step(params, bt, mk):
    o, u, w, _ = predict(params, bt, mk)
    lp, n = bin_logpred(bt, o, u, w, mk)
    lp0 = null_logpred(bt, mk)
    return lp, n, lp0


def train(out_prefix, paths, steps=4000, B=16, lr=1e-3, seed=0, eval_every=250, val_fields=None):
    data = Data(paths)
    tr, va = split(data, seed=seed, val_fields=val_fields)
    print(f"{data.N} stars ({len(tr)} train / {len(va)} val), {data.n.sum()} rows; config {CFG}", flush=True)
    params = init_params(jax.random.PRNGKey(seed))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, 200, steps, lr * 0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    state = opt.init(params)

    @jax.jit
    def step(params, state, bt, mk):
        l, g = jax.value_and_grad(loss_fn)(params, bt, mk)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, l

    rng = np.random.default_rng(seed)
    log, k, t0, run = [], 0, time.time(), []
    while k < steps:
        for bi in batches(data, tr, B, rng):
            bt = {kk: jnp.asarray(v) for kk, v in data.batch(bi).items()}
            mk = jnp.asarray(masks_for(data, bi, rng))
            params, state, l = step(params, state, bt, mk)
            run.append(float(l))
            k += 1
            if k % eval_every == 0 or k == steps:
                ev = evaluate(params, data, va)
                d_nll = (ev.lp_mae.sum() - ev.lp_null.sum()) / ev.n_masked.sum()
                rec = dict(step=k, train_nll=float(np.mean(run[-eval_every:])),
                           val_nll=float(-ev.lp_mae.sum() / ev.n_masked.sum()),
                           val_null_nll=float(-ev.lp_null.sum() / ev.n_masked.sum()),
                           val_gain_nats_per_row=float(d_nll), t=time.time() - t0)
                log.append(rec)
                print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items()}),
                      flush=True)
            if k >= steps:
                break
    save_params(params, f"{out_prefix}_params.pkl")
    pd.DataFrame(log).to_csv(f"{out_prefix}_log.csv", index=False)
    ev = evaluate(params, data, va)
    ev["name"] = data.names[ev.star]
    ev.to_csv(f"{out_prefix}_val.csv", index=False)
    return params, data


@jax.jit
def _embed_step(params, bt):
    B = bt["valid"].shape[0]
    zb, zs = encode(params, bt, jnp.zeros((B, NB), bool))
    nb = jax.ops.segment_sum(bt["valid"].reshape(-1).astype(jnp.float32),
                             (jnp.arange(B)[:, None] * NB + bt["bin"]).reshape(-1), num_segments=B * NB).reshape(B, NB)
    occ = (nb > 0).astype(jnp.float32)[..., None]
    return jnp.concatenate([zs, (zb * occ).sum(1) / jnp.maximum(occ.sum(1), 1.0)], -1)


def embeddings(params, data, B=16):
    """Star embedding: [star-token state, mean of occupied bin states], nothing masked."""
    out = []
    for s in range(0, data.N, B):
        bi = np.arange(s, min(s + B, data.N))
        bt = {k: jnp.asarray(v) for k, v in data.batch(bi).items()}
        out.append(np.asarray(_embed_step(params, bt)))
    return np.concatenate(out)


def analyze(out_prefix, paths, kernels, val_fields=None):
    """Validation stars: per-star masked-NLL gain over the null for the MAE and the GP baseline, against the
    star's variability; embeddings of all stars. kernels: list of noise.json paths, one per field."""
    jax.config.update("jax_enable_x64", False)
    data = Data(paths)
    _, va = split(data, val_fields=val_fields)
    params = load_params(f"{out_prefix}_params.pkl")
    kps = {}
    for k, path in enumerate(kernels):
        with open(path) as f:
            kps[k] = {kk: v for kk, v in json.load(f).items() if kk in ("A_s", "l_s", "A_l", "l_l")}
    ev = evaluate(params, data, va).merge(evaluate_gp(data, va, kps)[["star", "lp_gp", "lp_gpml"]], on="star")
    ev["name"], ev["field"] = data.names[ev.star], data.field[ev.star]
    ev["log_s"] = data.star["s_log_s"][ev.star]
    ev["b"] = data.star["s_b"][ev.star]
    for m in ("mae", "gp", "gpml"):
        ev[f"gain_{m}"] = (ev[f"lp_{m}"] - ev.lp_null) / ev.n_masked
    ev.to_csv(f"{out_prefix}_analysis.csv", index=False)
    tot = lambda g, m: (g[f"lp_{m}"].sum() - g.lp_null.sum()) / g.n_masked.sum()
    print(f"val stars {len(ev)}: pooled gain over null [nats/plate]  MAE {tot(ev, 'mae'):+.4f}   "
          f"GP-field {tot(ev, 'gp'):+.4f}   GP-REML {tot(ev, 'gpml'):+.4f}")
    ev["s_q"] = pd.qcut(ev.log_s, 4, labels=["s Q1 (quietest)", "s Q2", "s Q3", "s Q4 (most variable)"])
    print(ev.groupby("s_q", observed=True).apply(
        lambda g: pd.Series({m: tot(g, m) for m in ("mae", "gp", "gpml")})).round(4).to_string())
    for m in ("gp", "gpml"):
        print(f"MAE beats {m} on {np.mean(ev.gain_mae > ev[f'gain_{m}']):.0%} of val stars")
    E = embeddings(params, data)
    np.savez(f"{out_prefix}_embeddings.npz", E=E, names=data.names, field=data.field,
             log_s=data.star["s_log_s"], b=data.star["s_b"], refmag=data.star["s_refmag"])
    return ev


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "analyze"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-fields", default="", help="comma-separated field indices held out for validation")
    ap.add_argument("--kernels", nargs="*", default=[], help="noise.json per field (analyze)")
    o = ap.parse_args()
    vf = [int(x) for x in o.val_fields.split(",") if x != ""]
    if o.cmd == "build":
        build_field(o.args[0], o.args[1])
    elif o.cmd == "train":
        jax.config.update("jax_enable_x64", False)    # train in float32 (hiermodel switches x64 on at import)
        train(o.args[0], o.args[1:], steps=o.steps, eval_every=o.eval_every, val_fields=vf)
    else:
        analyze(o.args[0], o.args[1:], o.kernels, val_fields=vf)
