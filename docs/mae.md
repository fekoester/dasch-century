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
   - a GP on the bin offsets with the drift kernel $K$ fitted by `noise.py`. This is the
     principled linear baseline the transformer has to beat.
2. **Anomaly search with a learned null.** For a window $W$, let the MAE predict $W$ from the rest
   of the light curve, then fit one free shift on top of its prediction:
   $$S_W=\max_D\log p(\text{rows}_W\,|\,o+D)-\log p(\text{rows}_W\,|\,o).$$
   This is the joint fit's likelihood-ratio test with the parametric null replaced by the learned
   one, which already knows the star's own variability.
   - Validation: injection–recovery against $\Lambda_{\rm joint}$, for boxes (where the joint fit
     is optimal) and for shapes it doesn't model (ramps, asymmetric dips, recurring eclipses).
3. **Embeddings:** structure against known variability (excess scatter $s_i$, $|z_b|$, the
   joint-fit $\Lambda$) and later Gaia DR3 / VSX classes.

## Known caveats

- **Leak into the null.** $\mu^0$ uses the star's $a_i,b_i,\delta_{i,s}$, fitted on all rows
  including the ones masked in training. With thousands of rows per star this is small for
  representation learning. For anomaly scores it matters, because $\delta_{i,s}$ can absorb an
  event (see `joint.py`).
- **Crowded fields.** They are less well calibrated (YZ Cep field: slope z robust sd 2.4), and
  the MAE will partly learn residual systematics there.
