# Idea C: DASCH century-scale variability: working notes (2026-12-14)

## Data access (verified)
- `pip install daschlab` (1.1.1). The API is https://api.starglass.cfa.harvard.edu/public (no key needed; `DASCHLAB_API_KEY` raises the rate limits).
- Endpoints: /dasch/dr7/{querycat, lightcurve, queryexps, platephot, cutout, mosaic_package}. querycat radius must be < 1 deg.
- Speed: ~1 s per light curve; 458 light curves in 95 s with 4 threads; ~350 KB/star gzipped JSON.
- Non-detections are rows with `limiting_mag_local` (a magnitude bound), so a censored likelihood is possible.
- Use APASS-calibrated light curves (`magcal_magdep`). Per Williams 2025, the ATLAS-refcat2 light curves show false trends from emulsion changes.

## Closest prior work
- Liu 2026, arXiv:2612.10405: a heuristic search of 218,695 DASCH stars for 12-20 yr dimmings with injection-recovery (43-59% completeness). The only survivor is YZ Cep (1924-1940, 1.1 mag). Benchmark and positive control.
- MFF-Net (Ma+ 2026, arXiv:2608.01391): neural per-plate calibration, fit per plate rather than jointly with stars.
- No ML on DASCH light curves, and no light-curve foundation model with shared per-exposure latents or a censored likelihood (from the subagent's search; spot-checked).

## Field test: 0.5 deg around KIC 8462852, B < 14, 448 stars
- Ensemble plate zero-points: median |zp| = 0.037 mag; 1% tail ~ -0.8 mag (bad plates); median per-plate scatter 0.17 mag.
- Formal slope z-scores are badly miscalibrated: |z|>3 for 313/448 stars (raw) and 91/448 (within-series). The errors are correlated across plates and series, and that correlation is what the hierarchical model has to absorb.
- Within-series slope spread across the field: 0.095 mag/century. This is the empirical null.
- KIC 8462852: raw +0.157 ± 0.012; with series offsets +0.087 ± 0.028 (single star), or +0.129 after ensemble zp plus series offsets. Relative to the field it is about 1 sigma of the empirical null, so it is not anomalous here (agrees with Hippke+ and Lund+ 2016).
- Change points pile up at 1962.6 across many unrelated stars, i.e. at the end of the Menzel gap or the start of the dnb series. That is a systematic, not astrophysics.

## Hierarchical model: lessons from the first fits (2026-12-14)
1. `CLOSE_TO_LIMITING` (AFLAGS bit 13) is the cut `lim - m_obs < 0.5` on the *observed* magnitude.
   Dropping those rows, as daschlab's standard rejections do, truncates the data on the value itself
   and biases dimmers bright. We treat them as censored at `L = lim - 0.5`.
2. Fit 1 (censoring with only a 1% contamination term) drove the limit offset to Delta = -7.5, which
   switches the censored likelihood off. Cause: a **dropout process**. Even on plates 1-2 mag deeper
   than the star, 11% of rows are non-detections (5% at more than 2 mag). Fix: pi_ip = sigmoid(alpha_p + beta_i),
   with a plate term (plate-wide failures) and a star term (source splitting, blends).
3. Fit 2 never converged: the objective kept falling while |grad| grew. Cause: the hierarchical-MAP
   funnel. For a series with few plates, tau_s -> 0 with z_p = zeta_s makes the log prior go to +inf.
   Log-normal hyperpriors do NOT fix it: the gain is ~ n_p |log tau|, linear and multiplied by the
   plate count, against a quadratic prior, so log tau* ~ log tau0 - 0.25 n_p. Fix: **fixed hyper-scales**
   (series means are still learned). Proper treatment later: marginalise (VI/HMC).
4. The detection factor matters. Delta (limit offset) only appears in censored terms, and each one
   prefers Delta -> -inf. The good rows must carry log[1 - Phi((m - lim - Delta)/w)] (selection on
   the observed magnitude). That term pins Delta (fitted: +0.01 to +0.02 mag, w ~ 0.21 mag).
5. CLOSE_TO_LIMITING detections of stars about 2 mag *below* the plate limit are false matches.
   Treating them as genuine near-limit detections gave rows with probability 1e-6 that dominated
   the fit. A "contamination" weight eps + (1-eps)Phi <= 1 is NOT normalised, so eps -> 1 makes
   every CTL row free. Fix: one categorical outcome per (star, plate):
   q_drop = pi, q_fake = eps(1-pi), q_real = (1-eps)(1-pi). Fitted eps ~ 0.2-0.3%.
6. Catalog entries with almost no detections (6 good out of 5,297 plates: source splitting) drift
   (log s -> 46). Require >= 100 good detections per star. Also drop non-detections on plates
   whose limit is more than 1.5 mag brighter than the star (Phi ~ 1, no information): about -40% rows.
7. L-BFGS was slow because of the centred parametrisation: the series means (zeta, kappa, gamma,
   alpha_bar) had gradients 10-100x larger than everything else. Switching to non-centred
   (z_p = zeta_s + dz_p), plus preconditioning series parameters by 1/sqrt(n_series) and globals
   by 1/sqrt(n_rows): converged (|g| < 0.1) in about 1000 iterations, and -log p improved by 8k nats.
8. **Star x series offsets** delta_{i,s} ~ N(0, 0.12^2). Residual blocks per (star, series) had
   0.125 mag rms against 0.020 expected (chi2/dof = 26): stars respond differently to each
   emulsion and series. Adding them improved log p by about 15,400 nats, and the **slope
   significances became calibrated**: z_b median +0.19, robust sd 0.96 (was 7.1). The b_i error
   marginalises delta exactly (Schur complement per (i, s) block).
   Trade-off: an event that spans most of one series' lifetime can be absorbed into delta_{i,s}.
9. Compute: about 1.8M rows after selection, about 0.4 s per L-BFGS step on 4 CPU threads (JAX, float64).

## Event scan and injection-recovery (first numbers, 117-star subsample)
- Censored box matched filter, Lambda = max over (t0, T, D) of the window log-likelihood gain.
- 30 injections on Liu's grid (1.0-2.5 mag, 12-20 yr, 1895-1975): 29/30 recovered above the
  *maximum* Lambda of the non-injected stars. Liu 2026 reports 43-59%. The two setups are not
  directly comparable: Liu worked at 218k-star scale with a review-list threshold, in crowded
  plane fields, with non-box shapes.
- Recovered parameters: median |dt0| = 0.4 yr, dT = -0.4 yr, dD = -0.14 mag.
- 59% of the in-window good detections become censored after injection, so most of the signal is
  in the censored rows (a detections-only ablation is in events.py).

## Full-field results (2026-12-14)
**KIC 8462852 field (447 stars, 1.78M rows; fit converged in about 8 min on CPU)**
- Slope z-scores: median +0.24, robust sd 1.11; |z| > 3 for 75 of 447 stars. Calibrated in the
  core; the tail holds the candidates.
- Injection-recovery, 100 box dimmings (1.0-2.5 mag, 12-20 yr, 1895-1975), refit of the star blocks
  with plates frozen:

  | threshold (quantile of non-injected Lambda) | censored likelihood | detections only |
  | --- | --- | --- |
  | 95% | 99/100 | 90/100 |
  | 99% | 99/100 | 75/100 |
  | 100% (max of field) | **96/100** | **57/100** |

  **The censored rows carry most of the information.**
- Timing is recovered well; the outliers sit at the Menzel gap. Depth is systematically
  *underestimated* (many 1.5 mag injections recovered at 0.5-0.75), because the null fit has already
  absorbed part of the event into a_i, s_i and delta_{i,s}.

**YZ Cep field (195 stars, |b| = 0.37 deg, crowded)**
- Blind: YZ Cep ranks **#1 of 186** (Lambda = 597; the next star has 67). Event t0 = 1925.0, T = 16 yr
  (Liu 2026: 1924-1940, 16.4-17.2 yr). Depth on the grid is 0.5 mag (Liu: 1.1 mag), the same
  absorption bias.
- Slope calibration is worse here: robust sd 2.38. Crowding and blends at low latitude call for
  more structure (blend flags as covariates, or a per-star robust scale).

## Next
1. **Joint event + null fit** (profile likelihood): refit a_i, s_i, delta_{i,s} *with* the event
   term, for the top candidates and all injections. This should fix the depth bias, and possibly
   the event-vs-series degeneracy.
2. Crowded-field calibration (YZ Cep field sd 2.4): blend/crowding covariates, AFLAGS blend bits.
3. Gaia DR3 cross-match for the slope-tail stars (known variables, giants, binaries).
4. Scale out: more fields (Liu's random plane fields), then the masked-autoencoder representation.

## Joint event + null fit (2026-12-14)
Profile likelihood per star with the plates frozen at the global fit. theta_i = (a, b, log s, beta,
delta_{i,.}) plus a smoothed box (D, t0, T) with kappa = 0.25 yr edges. Levenberg-Marquardt with a
Gauss-Newton Hessian through the per-row latents (mu, var0, eta), vmapped over row-bucketed batches
of stars. Exact 42x42 Hessians were about 50x slower: >10 min for 186 stars, against about 2 min now.

**YZ Cep (blind, field of 186):** rank #1, Lambda_joint = 1745 (next: 104).
D = 1.095 +/- 0.014 mag, t0 = 1924.3, T = 16.96 yr. Liu 2026: median 1.10 mag, 1924-1940,
16.4-17.2 yr. The scan's depth bias (0.5 mag) is gone. In the joint solution the star is flat at
B = 12.05 before and after; the apparent 0.3 mag "step across the Menzel gap" was the null fit
absorbing the event. The yearly medians of *detections* inside the dip lie above (brighter than) the
model: that is selection bias, since only the bright tail is detected, and it is exactly what the
censored likelihood corrects. Hint of a non-box shape (deeper 1926-30, shallower around 1935):
try trapezoid/asymmetric shapes.

**KIC field, 100 injections (same grid as before):**

| | grid scan on the null fit | joint fit |
| --- | --- | --- |
| depth bias (median) | -0.21 mag | **+0.02 mag** |
| depth scatter (robust sd) | 0.50 mag | **0.10 mag** |
| completeness at the max-of-field threshold | 96/100 | 93/100 |
| completeness at the 99% threshold | 99/100 | 97/100 |

- t0 median |dt0| = 0.52 yr; T biased short by 1.6 yr (soft edges plus plate sparsity at the edges).
- The depth *pull* has robust sd 2.1, so eD is underestimated by about 2x: the errors are
  conditional on frozen plates and Gauss-Newton. Fix: inflate by the empirical pull, or propagate
  plate uncertainty.
- The max of the field's Lambda_joint (96) is set by a few real variables in the field. The
  threshold should come from a variability-class-aware null, not the raw maximum.
