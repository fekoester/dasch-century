# Likelihood-native masked autoencoder

## Why not a standard light-curve MAE

DASCH light curves break the assumptions of off-the-shelf sequence models:
1. **Plate systematics dominate.** Each plate's zero-point, magnitude term and colour term are
   comparable to the signals we want. A model trained on raw magnitudes spends its capacity
   learning plates.
2. **Most information is censored.** For a typical star, 60–80% of the rows are non-detections
   or near-limit flags. A regression loss on detected magnitudes throws them away and, worse,
   learns a selection-biased curve (only the bright tail is detected when a star is faint).
3. **Sampling is irregular over a century,** with a 15-year hole (the Menzel gap, about 1953–68),
   and from 0 to several hundred plates per season.

So the MAE sits **on top of** the hierarchical model (`hiermodel.py`) and uses **its likelihood as
the reconstruction loss**.

## Model

For star $i$ and plate $p$ the hierarchical fit gives:
- the calibrated null mean $\mu^0_{ip}=a_i+b_i\tau_p+\delta_{i,s}+z_p+k_p r_i+c_p\chi_i$
- the variance $s_i^2+v_p^2$
- the dropout logit $\eta_{ip}$
- the selection globals $(\Delta,w,\varepsilon)$

The MAE models the star's deviation from the null as a stochastic process $x_i(t)$, at the
resolution of half-year bins $b$:
$$
x_b\sim\mathcal N(o_b,u_b^2),\qquad m_{ip}\,|\,x_b\sim\text{row model}\big(\mu^0_{ip}+x_b,\;s_i^2+v_p^2+w_b^2\big).
$$
Here $o_b$ is the predicted offset and $u_b$ its uncertainty given the context. $w_b$ is jitter
within the bin, which absorbs variability faster than half a year (pulsators, eclipses).
The row model is the censored categorical likelihood of `hiermodel.row_terms`:
- **good detection:** Student-t₅ × detection probability
- **near-limit:** interval-censored, plus false matches
- **non-detection:** dropout + $\Phi$

**Predictive of a masked bin.** The rows of a bin share $x_b$, so their predictive does not
factorise over rows. It is integrated exactly with $K=12$ Gauss–Hermite nodes:
$$
\log p(\text{rows}_b\,|\,\text{ctx})=\log\sum_k\frac{w_k}{\sqrt\pi}\prod_{r\in b}p\big(y_r\,|\,\mu^0_r+o_b+\sqrt2\,u_b z_k,\;\cdot\big).
$$
**Loss:** $-\sum_{b\in\text{masked}}\log p(\text{rows}_b\,|\,\text{ctx})\,/\,\#\text{masked rows}$, in nats per plate.
The null model is the point $o=u=w=0$. The smoke test checks that the quadrature reproduces it
exactly, so
$$
\mathcal G=\frac{\log p_{\rm MAE}-\log p_{\rm null}}{\#\text{rows}}
$$
measures, in nats per plate, how much the context predicts beyond the calibrated null.

## Architecture

- **Rows → bin tokens:** a set encoder, so the bin token doesn't depend on row order.
  - $\phi$ is a 2-layer MLP over per-row features: outcome one-hot, residual $m-\mu^0$ (good rows),
    depth $\text{lim}-\mu^0$, $\log e$, $\tfrac12\log\mathrm{var}_0$, dropout probability, and
    position within the bin.
  - It is mean-pooled per bin and concatenated with $\log(1+n_b)$.
  - Empty bins get a learned token; masked bins get a learned mask token.
- **Time:** 16 Fourier pairs with periods from 1 to 250 yr.
- **Star token:**
  - brightness relative to the median plate limit
  - B, colour, $\log s_i$, $b_i$, $\beta_i$, $\log n$
- **Transformer:** pre-LN, $d=64$, 4 layers, 4 heads, over [star, 210 bins]. The head outputs
  $(o_b,\ \mathrm{softplus}\to u_b,\ \mathrm{softplus}\to w_b)$, initialised near the null.
- **Embedding:** the star token's output (later concatenated with pooled bin states).

## Masking

Contiguous spans of log-uniform length, 0.5–20 yr, until 35% of the non-empty bins are hidden.
Spans, not scattered bins, because the targets of interest (dimming episodes, slow drifts) last
years. Scattered masking would let the model interpolate from neighbouring seasons and learn
nothing about long-range structure.

## Evaluation plan

1. **Masked NLL** on held-out stars with fixed masks, against:
   - the calibrated null ($\mathcal G$ above);
   - GP regression of the masked bin offsets from the visible ones, $f\sim\mathcal{GP}(0,k)$
     (zero mean = the null's $a_i+b_i\tau$, as for the MAE). Each visible bin enters through
     its full censored likelihood $L_b(X)=\prod_{r\in b}p(\text{row}_r\,|\,\mu^0_r+X)$ on a grid
     $X\in[-4,6]$. Inference is by **expectation propagation**: Gaussian sites
     $\tilde t_b=\tilde Z_b\,\mathcal N(X;\tilde\mu_b,\tilde\sigma_b^2)$ are fitted by matching moments of
     the tilted $L_b(X)\,\mathcal N(X;\mu_{-b},\sigma_{-b}^2)$, with parallel updates and damping 0.5.
     The masked bins are predicted as $(o_b,u_b)$ and scored with the same Gauss–Hermite
     predictive as the MAE.
     - **Why EP.** A first version summarised each bin by its flat-prior moments $(m_b,v_b)$
       and ran a Gaussian GP on those. Bins with only non-detections have one-sided $L_b$, so that
       summary reads as a pseudo-measurement $m_b\approx+2.5\pm1.9$ mag. The evidence then
       drove $A$ to the edge of its grid, which cost up to $-365$ nats on single quiet stars.
       Under EP such a bin is a near-flat site unless the cavity reaches the plate limit.
     - **GP-field:** the short component of the field drift kernel only,
       $k=A_s e^{-\Delta/l_s}$. The long component ($l_l\sim10^2$ yr) is a per-star constant
       that $a_i$ already absorbs. Keeping it, as the first prototype did, only inflated $u_b$.
     - **GP-ML:** a per-star kernel $A e^{-\Delta/l}$, with $(A,l)$ chosen by maximum EP
       evidence on the visible bins:
       $$\log Z_{\rm EP}=\log\mathcal N(\tilde\mu;0,K+\tilde\Sigma)+\sum_b\Big[\log\hat Z_b
         +\tfrac12\log 2\pi(\sigma_{-b}^2+\tilde\sigma_b^2)+\frac{(\mu_{-b}-\tilde\mu_b)^2}{2(\sigma_{-b}^2+\tilde\sigma_b^2)}\Big]$$
       on a grid $A\in[10^{-5},0.3]$ mag², $l\in\{0.5,\dots,32\}$ yr. The grid reaches $A\to0$,
       so the null is nested. This is the strong linear baseline: a per-star stationary Gaussian
       process with the correct censored likelihood.
   - Validation is by **whole held-out fields** (`--val-fields`), so the model never sees the field's
     plates or stars.
2. **Anomaly search with a learned null.** For a window $W$, let the MAE predict $W$ from the rest
   of the light curve, then fit one free shift on top of its prediction:
   $$S_W=\max_D\log p(\text{rows}_W\,|\,o+D)-\log p(\text{rows}_W\,|\,o).$$
   This is the joint fit's likelihood-ratio test with the parametric null replaced by the learned
   one, which already knows the star's own variability.
   - Validation: injection–recovery against $\Lambda_{\rm joint}$, for boxes (where the joint fit
     is optimal) and for shapes it doesn't model (ramps, asymmetric dips, recurring eclipses).
3. **Embeddings:** structure against known variability (excess scatter $s_i$, $|z_b|$, the
   joint-fit $\Lambda$) and later Gaia DR3 / VSX classes.

## Results

### Prototype (2 fields, random 15% star split)
- 633 stars, 4000 steps. The MAE gains $+1.3$ millinats per masked plate over the null.
- The original Gaussian GP with the full field kernel lost $-2.1$ millinats per plate.
- This split is in-distribution: validation stars share plates and fields with the training stars.

### All fields, whole-field hold-out (`figures/mae_all/fig_mae_gain.png`)
- **Setup:** 13 fields, 3262 stars, $1.1\times10^7$ plate rows. Trained on 11 fields (2844 stars).
  Validated on two fields never seen in training: f330p30 (240 stars) and f110p35 (178 stars).
  12k steps, about 63 min on 4 CPUs.
- **Training curve:** the validation gain plateaus at $\approx+0.4$ millinats/plate from step 4k on.

| val (418 stars) | pooled gain [millinats/plate] | 95% bootstrap CI | total [nats] |
|---|---|---|---|
| MAE | **+0.40** | [+0.16, +0.57] | +179 |
| GP-ML (per-star kernel, EP) | −0.12 | [−0.32, +0.09] | −60 |
| GP-field (short field kernel, EP) | −2.4 | | −1186 |
| MAE − GP-ML | +0.48 | [+0.26, +0.71] | +238 |

- **Per field:** f110p35 (the field with strong slow drift, $A_l=0.016$ mag², $l_l=27$ yr) gives
  MAE $+0.68$ and GP-ML $-0.24$. f330p30 gives MAE $+0.17$ and GP-ML $-0.05$.
- **By excess-scatter quartile:**

| quartile | MAE | GP-ML | GP-field | MAE > GP-ML |
|---|---|---|---|---|
| Q1 (quietest) | +0.03 | −0.21 | −1.73 | 44% |
| Q2 | −0.34 | −0.25 | −1.90 | 42% |
| Q3 | +0.18 | −0.22 | −5.65 | 58% |
| Q4 (most variable) | **+1.69** | +0.23 | −0.55 | 65% |

- **Pairwise tests:**
  - MAE vs GP-ML: Wilcoxon $p=0.004$ on per-star gains.
  - MAE vs GP-field: wins on 86% of stars ($p\sim10^{-48}$).
  - MAE vs null: wins on 46% of stars ($p=0.78$). The median star gains nothing; the pooled
    gain comes from variable stars, and the gain correlates with $s_i$ (Spearman 0.24) and $|b|$ (0.29).
- **Robustness:** trimming the 5 best and 5 worst stars leaves the MAE total at +133 nats.

**Reading.** Across fields, the learned null transfers, but the in-field gain ($+1.3$) shrinks to
$+0.4$ on new fields. A per-star stationary GP with the correct censored likelihood is no better
than the hierarchical null: its evidence-selected kernels overfit as often as they help, and only
22% of stars beat the null. The MAE's advantage is concentrated in the most variable quartile.
There, structure is non-stationary: episodes, ramps and season-dependent behaviour that one
exponential kernel cannot represent. In Q2 the MAE is slightly worse than both the null and GP-ML.
That is the price of a learned prior on stars with nothing to learn.

## Known caveats

- **Leak into the null.** $\mu^0$ uses the star's $a_i,b_i,\delta_{i,s}$, fitted on all rows
  including the ones masked in training. With thousands of rows per star this is small for
  representation learning. For anomaly scores it matters, because $\delta_{i,s}$ can absorb an
  event (see `joint.py`).
- **Crowded fields.** They are less well calibrated (YZ Cep field: slope z robust sd 2.4), and
  the MAE will partly learn residual systematics there.
