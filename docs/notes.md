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

## Error bars and duration bias fixed (2026-12-14, later)

**Diagnosis.** The v1 joint fit had depth pulls with robust sd 2.1 and T 1.6 yr short. Five separate causes:

1. **Correlated residuals** (`noise.py`). Covariance of night-mean residuals vs lag, KIC field:
   - within-night covariance 0.004 mag², against a per-row variance of 0.056 (rho ~ 0.07);
   - an extra 0.0014 mag² decaying over about 3 yr;
   - a near-constant ~0.0025 mag² per-star offset of the detections. It is harmless, since a_i
     absorbs it (the response weights c satisfy sum c ~ 0).
   - Window-contrast pulls on null stars are 1.45 for windows under a year and 1.8 at 16 yr.
2. **Coarse scan grid.** The fitted T tracked the scan's T grid {12, 16, 20} (correlation 0.92), and
   soft edges have no gradient across gaps between plates.
3. **delta absorbs events.** Star × series offsets swallow the dimming when a series observed the
   star mostly during it. Example: delta_mc = +1.33, delta_md = +0.87 for an injected 1.65-mag event;
   the fit then found a 2.7-yr fragment.
4. **Soft edges are pulled inward.** Undimmed detections just outside an event are far more
   informative than censored rows just inside.
5. **Two injection-test bugs.**
   - Rows that were already CTL inside the window were not dimmed, so the model saw "detections" of a
     star that should be invisible.
   - The detection threshold was a hard cut, while the model, fitted on real data, has a soft one
     (w = 0.21 mag).
   - These biased the *test*, not the model. `inject()` now follows the fitted selection function.

**Fixes (joint.py v2).**
- **Hard box; edges never moved by gradients.**
  - Coarse 0.1-yr profile over ±10 yr, then an exact profile over the inter-night intervals.
  - Edge posterior on the piecewise-constant likelihood: p_k ∝ exp(−nlp_k) · width_k, with
    sd² = Σ p (mid − mean)² + Σ p width²/12.
  - The reported edges are posterior means. The MAP interval is attracted outward by isolated
    non-detections next to the event, which biased T by +0.4 yr.
- **Inits** from a scan of the delta-free null, starting with delta = 0 (plus one init from the full null).
- **Depth error:** σ_D² = night-clustered sandwich + cᵀKc (drift kernel K from `noise.py`) + edge
  propagation.

**KIC field, 100 injections (v2 vs v1):**

| | v1 | v2 |
| --- | --- | --- |
| completeness at the 99% / max-of-field threshold | 97 / 93 | 99 / 99 |
| depth bias, robust sd | +0.017, 0.095 mag | +0.004, 0.039 mag |
| depth pull robust sd (within 1σ / 2σ) | 2.12 | 0.94 (71% / 91%) |
| T bias, robust sd | −1.57 yr | 0.00, 0.25 yr |
| t0 / t1 / T pull robust sd | — | 1.13 / 1.06 / 1.06 (96–97% within 2σ) |

**YZ Cep (v2), blind, field of 186 stars:** rank #1, Lambda = 1734 (next star: 102).
D = 1.077 ± 0.037 mag; t0 = 1924.21 ± 0.13; t1 = 1941.24 ± 0.11; T = 17.03 ± 0.17 yr.
Liu 2026: 1.10 mag, 16.4–17.2 yr.

The depth pulls still have slightly heavy tails: 91% within 2σ against 95% expected.

## Learned-null search, overnight run (2026-12-15, JST)

The MAE (13 fields, f330p30 and f110p35 held out) is used as the null for a windowed shift test,
$S_W=\max_D\ell_W(D)-\ell_W(0)$ (`mae_search.py`, details in `docs/mae.md`). Everything below is on
the two held-out fields unless stated otherwise.

**Calibration.** Over 218k windows, $P(2S_W>\chi^2_{1,q})$ = 0.048 / 0.014 / 0.0038 for
q = 0.05 / 0.01 / 0.001.

**Injection–recovery by shape** (`figures/search/fig_shapes.png`).
- **Setup:** seed 0, so every shape uses the same stars, depths, durations and epochs. Thresholds
  are each field's 99% quantile of that method's statistic over its real stars. Only observable
  injections count (≥ 10 detections where the profile is > 0.5).

| shape | n | joint box fit | MAE (v1) | joint-only / MAE-only |
|---|---|---|---|---|
| box | 107 | 76% | 77% | 3 / 4 |
| asymmetric dip (ingress 0.1T, egress 0.9T) | 75 | 52% | 55% | 4 / 6 |
| recurring eclipses (width 0.1P) | 179 | 41% | 37% | 12 / 6 |
| ramp, then plateau to 1990 | 180 | **54%** | 41% | 29 / 5 |

- **The hypothesis that a shape-agnostic learned null beats the box on non-box shapes is not
  supported.** It ties on transients and loses on persistent and recurring changes. In both losing
  cases the visible context partly *predicts* the event:
  - **Plateau:** a faded plateau is visible next to every two-sided window, so the MAE expects the
    faded level.
  - **Recurring eclipses:** the other eclipses are in context.
  - The joint fit instead refits $a_i,b_i$ under each hypothesis and lets the box run to the end
    of the archive.
- **Remedy under test (v3):** one-sided windows. Hide everything after (or before) $t$, i.e.
  forecast from the past alone, with the model trained on such masks (`--tail-frac 0.25`).

**Star-token leak (found on YZ Cep).**
- **What happens:** for YZ Cep's 1925–41 window the MAE predicts no offset ($o\approx0$) but
  $u=0.35$ mag per bin. That gives $S=27.6$, against 605.8 with the hierarchical null on the same
  window ($D=0.50$ vs 0.57).
- **Not memorisation:** the predicted offset is zero.
- **The cause:** the star token carries $\log s_i$, $b_i$ and $\beta_i$, which are fitted on all
  rows. The event inflates $s_i$ to 0.34 mag, and the MAE reads this as "a very variable star".
- **Remedy under test (v2, `--noleak`):** retrain with those inputs zeroed.
- **Correction (03:05): the star token is not the main cause.** The leak-free v2 predicts an even
  broader $u=0.43$ for this window, with the same $S=27.3$ (and $D=0.63$).
- **The real leak is $\mu^0$.** Relative to $\mu^0$, YZ Cep's *visible* bins sit at
  $-0.24\ldots-0.31$ mag (1885–1924) and $-0.21$ (1941–53): $a_i$ is dragged about 0.25 mag faint
  by the star's own dip.
  - The MAE still predicts $o\approx0$. In training, $\mu^0$ was always fitted *with* the hidden
    rows, so the visible level never disagreed with it, and the model learned to trust $\mu^0$.
  - So the window is tested against a contaminated baseline: $D\approx0.5$–0.6, against about 0.8
    relative to the surrounding level and 1.08 in the joint fit, which refits $a,b$.
- **Remedy under test (v3):** per-sample level and slope jitter of $\mu^0$ in training
  ($\epsilon_0\sim\mathcal N(0,0.3^2)$ mag, $\epsilon_1\sim\mathcal N(0,0.3^2)$ mag/century).
  - The model must then re-estimate level and slope from the visible bins, which makes the leaked
    $a_i,b_i$ irrelevant at test time.
  - v3 also has `--noleak` and `--tail-frac 0.25`.

**Boyajian's star (KIC 8462852).**
- No episodic event: $S_{\max}=2.75$, all windows $|D|<0.16$ mag.
- The hierarchical secular slope is $b=0.100$ mag/century: a fade, but smaller than Schaefer's
  0.164 ± 0.013.

**What the top of the real list is made of** (held-out fields; `results/search_heldout_stars.csv`):
1. **Field-coherent plate systematics.**
   - In f330p30, 10 of the 11 stars with a 1%-level hit in the 1980.5 window brighten.
   - `coherence()` flags (field, window) cells with a binomial excess of same-sign hits
     ($p<10^{-4}$). That removes 0.4% of windows, and 5 stars' best windows.
   - A looser $p<10^{-3}$ also vetoes 20-yr windows (6% of all windows), so it was not adopted.
   - **The veto raises completeness.** Applying the real fields' vetoes to the injected stars and
     re-deriving the 99% thresholds from the vetoed real stars lowers the f330p30 threshold
     (S 21.4 → 17.8) while barely touching injected events.
     - box 76.6 → 78.5%, asym 54.7 → 56.0%, periodic 37.4 → 39.1%, ramp 41.1 → 43.9%.
2. **The late plate series (1973–1989).** 6 of the top 15, mostly non-detection-driven.
3. **Bright-star losses.** E.g. a 7.5-mag star with zero detections 1889–1897 on 13-mag plates
   (flag `bright`).
4. **Few-point outliers.** 1–2 detections 2–3 mag too bright in one bin (flag `few`).
5. **Small, precise, star-specific multi-year shifts** (0.04–0.3 mag).
   - Colour or magnitude coherence across the field? No: same-tercile stars have median z ≈ 0.
   - The plate-series test (`scripts/series_check.py`) asks whether independent telescopes see the
     shift at the same time.
   - **Consistent across series:**
     - 6:127122013, +0.169 ± 0.025 mag in 1941–45 (5 series, homogeneity p = 0.35)
     - 6:126303894, −0.152 ± 0.027 mag in 1923–27 (p = 0.36)
     - 6:126063467, −0.28 ± 0.05 mag in 1967–69 (p = 0.54)
     - 7:132568914, −0.065 ± 0.007 mag in 1917–33 (p = 0.27)
   - **Series-specific (p ≤ 10⁻³), so artefacts:**
     - 7:132436178: two detection clusters 3.5 mag apart, which looks like a neighbour mismatch
     - 7:132398228
     - 6:127141921

## All 13 fields: candidate list and vetting (2026-12-15, 04:30 JST)

The search ran on the 11 training fields too (2844 stars, finished 04:17 JST). Together with the
held-out fields that gives 3262 stars.
- The MAE was trained on the training fields' light curves, so it may have partly memorised their
  events, which would lower $S$ there. The held-out fields remain the clean test.

**Pipeline.** `scripts/candidates.py` then `scripts/series_check.py`.
- `candidates.py`: coherence veto per field, $S_{\rm clean}$, per-field 99% quantile, quality flags.
  Output: `results/search_all_candidates.csv`.
- `series_check.py` runs four tests on the top 40 unflagged stars
  (`results/search_all_vetting.csv`):
  1. **Plate-series shifts** (as before).
  2. **Detection fraction** on plates deep enough to see the star ($\ell-\mu^0\ge0.75$), inside vs
     outside the window, per series.
  3. **Nearest-neighbour shift** on the same plates, plus the differential light curve. This tests
     for local zero-point errors.
  4. **Two-level test** for blends and misidentifications.
     - A star that really moves by $D$ sits at the new level on every plate of the window.
     - A neighbour picked up on some plates gives both levels at once, alternating from plate to
       plate, and usually also outside the window.
- `verdict()` turns these into one class per star. `scripts/vet_plot.py` draws residuals by series.

**Fields where the 99% quantile is exceeded.**
- 22 unflagged stars have $S_{\rm clean}$ above their field's 99% quantile.
- The field maxima reach 172 (f350p60), 55 (f100p20) and 51 (f005p60).

**Verdicts for the top 40 unflagged:**

| class | n | what it is |
|---|---|---|
| blend / misidentification: two levels | 12 | includes the top two by $S$ (172, 55): a second population 1.5–3 mag brighter on some plates of some series, often across decades |
| too few detections per series (brightenings) | 6 | ≤ 3 detections per series in the window, so not testable |
| fade carried by non-detections | 6 | detections in the window sit at the baseline, and the deep-plate detection fraction is normal ($|z|<1.4$); see below |
| single series | 6 | shift seen by one telescope only |
| series-inconsistent | 2 | |
| multi-series consistent | 8 | see below |

**Why the series test alone is not enough.**
- The f285p15 brightening of 2.2 mag in 1917–19 passes the series test: two series, p = 0.51,
  neighbours flat.
- It is nevertheless a blend: on b and mf plates taken days apart the star reads 13.2 or 11.2.
  - The window catches the years in which those two series dominate.
- The two-level test is what catches it.

**Fades carried by non-detections.**
- Typical case: 157578829, $D=+3.7$ mag in 1917–33, $S=151$.
- These come from plates that, according to the null and the selection function, should have
  detected the star.
- But the same series' deep plates *outside* the window detect it equally rarely.
- So the selection function is miscalibrated for these stars. It is not a fade.

**Multi-series consistent (8).** Visual check in `figures/search/fig_vetting.png`.
- **YZ Cep** (1:155573923).
  - All 6 series agree in sign.
  - Amplitudes are heterogeneous (+0.40 to +1.08 mag, homogeneity p ≈ 0), so the dip may depend on
    each series' passband.
  - Deep-plate detection deficit z = −34.
  - This is what a real event looks like in these tests.
- **3:157265429** (f005p60; RA 5.4837, Dec +59.4969; B ≈ 13.1).
  - Smooth dimming from about 1925, minimum near 1933 at about +0.35 mag, recovered by about 1940.
  - +0.26 ± 0.02 mag in the 1929–37 window, seen by 5 series (4 individually at > 2σ,
    homogeneity p = 0.35).
  - Neighbours flat ($-0.01\pm0.01$); deep-plate detection fraction normal.
  - **The best new candidate:** a small, decade-long, YZ Cep-like dimming.
  - No joint-model run on f005p60 yet.
- **8:149583472** (f320p50; RA 320.6116, Dec +50.3991).
  - Gradual fade of about 0.2 mag over 1945–53, back at the baseline after the gap.
  - +0.15 ± 0.02 mag over 3 series (p = 0.04).
  - Caution: the window ends where most series end (the 1953 gap), so a late-series calibration
    drift is possible.
- **3:157854983** (f005p60, B = 10.0).
  - +0.17 ± 0.02 mag in 1923–27, 3 series.
  - Mostly carried by the ay series, which exists only in those years. Weak.
- **6:127122013** (f330p30). +0.17 mag in 1941–45; see the earlier section.
- **Not credible:**
  - 4:105899253: the mf series reads 1 mag brighter in 1950–53 while the others stay at the
    baseline. Another mf two-level case, which the rule-based verdict misses because the shift is
    below 0.7 mag.
  - 12:157797356 (+0.05) and 7:132568914 (−0.07): long, tiny, and of no interest.

**Lesson.**
- At the top of the real-data list, the learned null finds mostly the photometric pipeline's
  failure modes: blends, the selection function, series composition.
- Each failure mode has a cheap, data-only test. After those tests, one new physical candidate
  stands out (3:157265429).
- Next: run the joint model on f005p60; check 157265429 on Gaia/2MASS for a close neighbour; look
  at DASCH cutouts of the 1930s plates.

## Leak-free MAE (v2, `--noleak`) on all shapes (2026-12-15, 04:20 JST)

Completeness at the field's 99% threshold, for injections with ≥ 10 detections in the event core
(`results/search_shape_recovery.csv`, `figures/search/fig_shapes.png`):

| shape | n | joint box fit | MAE v1 | MAE v2 noleak | v2-only / joint-only |
|---|---|---|---|---|---|
| box | 107 | 76% | 77% | **80%** | 7 / 2 |
| asymmetric dip | 75 | 52% | 55% | **56%** | 6 / 3 |
| recurring eclipses | 179 | 41% | 37% | **41%** | 11 / 11 |
| ramp + plateau | 180 | **54%** | 41% | 44% | 5 / 23 |

- Zeroing the three star features fitted on all rows ($\log s$, $b$, $\beta$) helps every shape, by
  1–4 points.
- Held-out calibration is unchanged.
- The remaining gap is ramps, and it sits in the deepest bin (≈ 1 mag): joint 92%, v2 63%.
  - A ramp that ends on a plateau lasting to 1990 is visible in the context bins after the window,
    so the MAE predicts the plateau and the window looks normal.
  - The joint fit instead compares against a straight-line null.
  - v3's one-sided (tail) masks train exactly this situation. The `--ends` head/tail windows test
    it at search time.

## Cross-check of the survivors with the joint model (2026-12-15, 04:50 JST)

Joint event + null fits on f005p60 (344 stars) and f320p50 (178 stars). Before this, the joint
model had only been run on the four other fields.

**3:157265429 (f005p60) is confirmed.**
- $\Lambda_{\rm joint}=125.5$: rank 3 of 344, field 99% quantile 75.8.
- $D=0.26\pm0.03$ mag over 1928.9–1937.9.
- This is the same depth and epoch as the MAE window ($+0.26\pm0.02$ by series). Two different
  nulls, a parametric line and a learned sequence model, find the same event.

**8:149583472 (f320p50): weaker support.**
- $\Lambda=65.4$: rank 5 of 178, field 99% quantile 74.5.
- $D=0.16\pm0.03$ over 1944.8–1958.5.
- Still possibly the end-of-series drift.

**The joint fit's own top of f005p60**, vetted the same way
(`results/search_f005p60_jointtop_vetting.csv`):
- **157602401** ($\Lambda=130$).
  - +0.30 mag in 1935.6–1937.3, 4 series all at > 2σ (p = 0.68), neighbours flat.
  - Real, but a very red star (colour 2.2, B = 12.3), so most likely a semi-regular red giant.
  - The MAE gives this window a low score (best $S$ = 8.8, rank 48).
  - That is the learned null doing its job: dips of this size are normal for stars like this one.
    A parametric null cannot know that.
- **157671535** ($\Lambda=141$).
  - −0.14 mag over 1934–45.
  - 4 of 5 series agree, but the amplitudes are heterogeneous (rh −0.32, p < 10⁻³): marginal.
- **The rest:** a fade carried by non-detections, a two-level blend, and a single-series shift.
- 157602401 and 157265429 both dip around 1936. They are 28′ apart, and neither one's neighbours
  move, so this is not one shared systematic.

## v3: jitter removes the μ0 leak but exposes a shared-level term (2026-12-15, 05:15 JST)

v3 configuration:
- `--noleak --tail-frac 0.25 --jitter 0.3,0.3`
- 12k steps
- head/tail ("ends") windows at search time

Training validation gain at the end: −0.0020 nats/row. This is not comparable with v1/v2, whose
validation masks had no tails and whose null was in-sample.

**YZ Cep, 1925–41 window.** v1 gives $S=27.6$, $D=0.50$; v3 gives $S=312$ ($S_{\rm cal}\approx250$),
$D=0.75\pm0.03$.
- The hierarchical null gives $S=606$ on the same window, and the level change relative to the
  surrounding years is about 0.8 mag.
- The μ0 jitter did what it was meant to. The model now estimates the star's level from the visible
  bins, so the leaked $a_i,b_i$ no longer absorb the event.
- The head window 1885–1925 also stands out ($D=-0.55$, $S_{\rm cal}\approx150$): the star was
  brighter before the dip than after it.

**Calibration problem.** Held-out real stars, fraction of windows with $2S$ above the χ²₁ 5/1/0.1%
points:

| model | span | head | tail |
|---|---|---|---|
| v1 | 0.048 / 0.014 / 0.004 | – | – |
| v2 noleak | 0.047 / 0.014 / 0.004 | – | – |
| v3 raw | 0.059 / 0.019 / 0.006 | 0.47 / 0.39 / 0.32 | 0.51 / 0.41 / 0.33 |
| v3 recalibrated per field | 0.047 / 0.014 / 0.004 | 0.066 / 0.026 / 0.009 | 0.091 / 0.041 / 0.017 |

Raw v3 spans are anticonservative only at long $L$: at the 1% level, 1.4% for L ≤ 2 bins but 7.2%
for L = 32–40.

**Why.**
- The head predicts *independent* per-bin offsets, $x_b\sim\mathcal N(o_b,u_b^2)$.
- Without the leak, the star's long-term level over the hidden stretch is uncertain, and that
  uncertainty is *shared* by all hidden bins.
- The factorised predictive counts it once per bin, so a single fitted $D$ over $n$ bins collects
  roughly $n$ times the evidence it should.
- In v1/v2 the leaked μ0 already carried the level, so the problem was invisible. **The leak and
  the calibration were the same thing.**

**Empirical-Bayes fix** (`mae_search.recal_table` / `recalibrate`, `scripts/recal.py`).
- Per calibration cell (span windows by $L$; head/tail windows by the decile of rows hidden, at most
  60% as in training) model the null as $\hat D\sim\mathcal N(m,\sigma_D^2+g^2)$.
  - $m$ and $g$ are set on the field's real held-out stars so that the median of the pull is the
    χ²₁ median.
- Then $S_{\rm cal}=\min\big(S,(\hat D-m)^2/2(\sigma_D^2+g^2)\big)$: the Laplace form of the
  likelihood ratio with the shared variance added.
  - The Laplace form is checked: $S$ and $\tfrac12(\hat D/\sigma_D)^2$ agree to a median log-ratio
    of 0.000, interquartile range 0.006.
- Fitted $g$: 0 for every v1/v2 cell; 0.005–0.009 mag for v3 spans with $L\ge16$; 0.006–0.029 mag
  for head/tail windows.
- **$g$ depends on the field.**
  - Calibrating on f110p35 and testing on f330p30 is calibrated (span 0.041 / 0.011 / 0.003).
  - The reverse direction is not (tail 2.4% at the 0.1% level).
  - So the cells are fitted per field; the per-field 99% thresholds are set per field anyway.
- The head/tail windows keep heavier-than-χ² tails after recalibration. That is plausibly real:
  long-term trends of real stars.

**The proper fix** is a shared-offset (rank-1) term in the predictive:
$x_b=o_b+\epsilon+\eta_b$, with $\epsilon\sim\mathcal N(0,g_W^2)$ predicted by the model per
masked stretch.
- Train with nested quadrature over $\epsilon$ outside and $x_b$ inside.
- At search time, marginalise $\epsilon$ under the null instead of maximising over it.

## v3 shape comparison (2026-12-15, 05:50 JST)

Completeness at the field's 99% threshold, for injections with ≥ 10 detections in the event core
(`figures/search/fig_shapes.png`):

| shape | joint | v1 | v2 noleak | v3 raw | v3 recalibrated |
|---|---|---|---|---|---|
| box (107) | 76% | 77% | **80%** | 4% | 75% |
| asymmetric dip (75) | 52% | 55% | 56% | 7% | **59%** |
| recurring eclipses (179) | **41%** | 37% | **41%** | 2% | 35% |
| ramp + plateau (180) | **54%** | 41% | 44% | 10% | 45% (deep bin: 72% vs v2 63%, joint 92%) |

**Raw v3 is useless for detection.** The heavy-tailed head/tail windows of real stars push the
per-field 99% threshold of $S_{\max}$ into the hundreds.

**Recalibrated v3 is about level with v2.**
- The recalibrated span windows alone give per-field thresholds of 27.0 (f330p30) and 23.8
  (f110p35), against v2's 17.9 and 21.8.
- v3 puts more evidence into injected events, as with YZ Cep ($S$ ×9), but also into the long-term
  wander of real stars. The field-relative ranking barely moves.
- Lesson: $S$ on a known event is not the metric. Only the rank against the same field's real stars
  is.

**Head/tail windows on their own detect 42% of ramps.** Combining span and head/tail windows
by their per-family tail probabilities (1% real-star rate) gives ramps 46.7%, box 75.7%,
asym 54.7%, periodic 34.1%.
- The ramp gap to the joint fit stays.
- Ramps whose plateau covers more than 60% of the rows are never tested by an end window, because
  of `MAX_FRAC`.

**Verdict.** v2 (noleak) is the best search model so far, and the cheapest.
- The v3 changes are right in principle: the leak is gone and the event estimates are honest
  (YZ Cep $D=0.75$ vs 0.50).
- They only pay off once the predictive represents the shared level, through the rank-1 term
  described above. Retraining with that term is the next modelling step.

## Field-relative ranks under v3 (2026-12-15, 06:30 JST)

v3 searches (span plus head/tail windows) of three training fields. Each field is recalibrated on
its own stars; this is an empirical null, fine for within-field ranks.

| star | field | v1 rank (S / field q99) | v3 recal. rank (S / field q99) | joint |
|---|---|---|---|---|
| YZ Cep 1:155573923 | field_yzcep (186) | 3 (27.6 / 28.3 = **0.98**) | **1** (240 / 32.5 = **7.4**) | Λ = 1734 |
| 3:157265429 | f005p60 (344) | 1 (50.9 / 25.5 = 2.0) | **1** (61.7 / 29.9 = 2.1) | rank 3 |
| 8:149583472 | f320p50 (178) | 6 | 9–13 (below q99) | rank 5 |
| 3:157602401 (red, joint's #1–2) | f005p60 | 48 | 4 (31.7 > q99) | rank 2 |

**This is where removing the μ0 leak pays off.**
- YZ Cep (a 16-yr, 0.8-mag dip) goes from just below the field's 99% point to 7× above it.
- The joint fit's red star 157602401, missed by v1, enters v3's 1% tail.

**Why the injection test hardly moved.**
- Injected durations are log-uniform in 0.5–20 yr, so most are short.
- The refitted $a_i,b_i$ absorb only a small part of a short event. They absorb a lot of a long one.

**The new candidate 157265429** is rank 1 in its field under every null: v1, v3, and the joint fit
(rank 3).

**The weaker f320p50 candidate** is not robust. It is consistent with the end-of-series drift
caveat.

## v4: a learned shared-level variance $g_W$ (2026-12-15, 06:30–07:20 JST)

**Goal:** have the model predict, per masked window, the shared-offset sd $g_W$ that the
empirical recalibration estimates per cell.

**Three attempts.**
1. **Second-order marginal (joint training).**
   - Objective: $\log\int\mathcal N(\epsilon;0,g^2)e^{\sum_b\ell_b(\epsilon)}d\epsilon\approx\sum_b\ell_b(0)+\frac{g^2A^2}{2(1+g^2C)}-\tfrac12\log(1+g^2C)$,
     with $A,C$ from forward-over-forward autodiff through the Gauss–Hermite bin predictive.
   - Exact as $g\to0$ and accurate where it was checked.
   - **But unbounded as an objective:** where the summed curvature is not negative, $C$ is
     clipped to 0 and the bonus $\tfrac12 g^2A^2$ is free. The model found this within 500 steps
     (validation NLL −58 nats/row).
2. **Adaptive Gauss–Hermite (joint training).**
   - One Newton step gives the posterior mode and width; K = 5 nodes there, reweighted by
     prior/proposal.
   - Matches a 3001-point grid to < 10⁻⁴ nats on v3's predictions, at 1.6× the cost.
   - **Diverged** (training NLL 58 at step 1000): censored bins make $\ell(\epsilon)$ one-sided, so
     the Newton step overshoots onto the steep side.
   - Lesson: a quadrature that is exact for the current model can still be broken by a model that
     is trained through it.
3. **Frozen trunk, head-only fit of the Newton shift (adopted).**
   - $\hat\epsilon=A/C$ (with $C\ge1$) is distributed as $\mathcal N(0,g^2+1/C)$ under the null;
     minimise $-\log\mathcal N(\hat\epsilon;0,g_W^2+1/C)$.
   - The inputs carry no gradient, and every parameter except a 64→64→1 MLP on the masked star
     token is frozen.
   - The loss is bounded in $g$, the per-bin predictive cannot change, and it costs 0.12 s/step.
   - At search: $S=\min\big(S,\hat D^2/2(\sigma_D^2+g_W^2)\big)$.

**Held-out calibration of the training-type masks** (multi-span, 25% one-sided), fraction of samples
above the χ²₁ 5/1/0.1% points:
- after 3000 steps: 5.3% / 1.4% / 0.5%
- with $g=0$: 12.4% at the 1% point

**Held-out search windows (v4, no per-field correction):**

| window | P(2S>3.84) | P(2S>6.63) | P(2S>10.83) | median $g_W$ |
|---|---|---|---|---|
| span | 0.043 | 0.012 | 0.003 | 0.010 |
| head (≤ 60% of rows hidden) | 0.064 | 0.019 | 0.006 | 0.011–0.012 |
| tail (≤ 60% of rows hidden) | 0.149 | 0.067 | 0.028 | 0.010–0.020 |

**Span windows are calibrated with no empirical correction.** Without the leak and without
recalibration, this is the first such model.
- $g_W$ barely depends on span length (0.0102–0.0104), which suggests the shared term is mostly
  the star's level, not slow wander.

**Tail windows are still too wide.**
- The learned $g$ (0.015–0.020) is about 1.5× too small against the empirical 0.018–0.029.
- The windows that hide the last 10–20% of rows isolate the 1970–89 plate series, whose
  photometric offsets the training masks (75% short spans) rarely isolate.

**v4 results (08:00 JST).**

YZ Cep, field_yzcep:
- Rank 1 of 186, at 4.1× the field's span 99% point (v1: 0.98×, rank 3; v3 recalibrated: 7.4×).
- The model gives this star a larger shared sd ($g_W=0.033$ against a typical 0.010), because its
  visible light curve already wanders. That costs some $S$ but needs no per-field fit.

Injections, field 99% threshold, head/tail windows limited to ≤ 60% of rows (now enforced in
`search_star`):

| shape | joint | v1 | v2 noleak | v3 recal. | v4 learned g |
|---|---|---|---|---|---|
| box | 76% | 77% | **80%** | 75% | 76% |
| asym | 52% | 55% | 56% | **59%** | 57% |
| periodic | **41%** | 37% | **41%** | 35% | 33% |
| ramp | **54%** | 41% | 44% | 45% | 42% |

Box + asym completeness by injected duration:

| duration | joint | v1 | v2 | v3c | v4 |
|---|---|---|---|---|---|
| ≤ 2 yr | 58% | 61% | 66% | 55% | 58% |
| 2–5 yr | 56% | 65% | 65% | 65% | 65% |
| 5–10 yr | 78% | 78% | 81% | 75% | 75% |
| 10–25 yr | 72% | 68% | 72% | 73% | 73% |

There are about 40–60 events per bin, so differences of ±7 points are noise.

**Summary of the model line.**
- Removing the leak (v3/v4) makes event estimates honest: YZ Cep $D=0.75$ rather than 0.50.
- It moves real long events far above their field's tail: YZ Cep goes from 0.98× to 4–7×.
- On the injected set it is a wash against v2, because v2's leaky null is also gentler on real
  stars' long-term wander, which keeps its thresholds low (17.9 vs 23–27).
- v4 is the first leak-free model calibrated without an empirical correction on span windows.
- For an *archive-wide* search I would now use **v4 spans + v2 as a second opinion**:
  - candidates must clear the field threshold of either model;
  - each candidate is then vetted by `series_check.py`.

## Candidate 3:157265429 (f005p60): plate-level check

Target: RA 5.483713, Dec +59.496878 (Cas, b ≈ −3°).
- APASS B = 13.13, color 0.86.
- ATLAS-refcat2 (Gaia-based) stdmag 12.63, color 0.64.
- Proper motion (31.4, −7.2) mas/yr.

**Neighbours (DASCH `querycat`, ATLAS-refcat2, complete to about 20–21 mag;
`results/cand_157265429_atlas_neighbours.csv`):**
- Nothing brighter than 20.3 lies within 29″.
- The nearest stars that could matter are 16.3 mag at 29″ and 17.4 at 36″. They are 3.6–4.8 mag fainter,
  so even total contamination could shift the target by at most about 0.04 mag.
- APASS lists an extra 16.4-mag GSC entry at 4.5″ with no colour. ATLAS/Gaia has no counterpart, so it is
  almost certainly spurious. Even if it were real, it would be about 5% of the flux.
- The APASS `v_flag` = 1 on the target is uninformative: 51 of the 53 APASS stars within 2′ have it.

**Independent photometry on the plate images** (`scripts/cutout_phot.py`):
- Data: 828 cutouts (rh, ac, i, rl, md; 1912–1952), each 20′ at 1.44″/px.
- Method: aperture of r = 10 px with an annulus of 22–32 px. On every plate a quadratic calibration
  m_cat(s) is fitted to 13 isolated ATLAS comparison stars of 11.5–15 mag.
- This shares nothing with the DASCH pipeline beyond the scans and the WCS.

| series | n in (1929–37.5) | n out | own Δm | DASCH Δm | comps: median / sd / max |
|---|---|---|---|---|---|
| rh | 57 | 208 | +0.24 ± 0.03 | +0.28 ± 0.03 | −0.01 / 0.03 / 0.06 |
| md | 26 | 13 | +0.32 ± 0.08 | +0.21 ± 0.09 | 0.00 / 0.05 / 0.11 |
| ac | 22 | 135 | +0.17 ± 0.08 | +0.33 ± 0.05 | 0.01 / 0.07 / 0.20 |
| i | 90 | 6 | +0.24 ± 0.10 | +0.10 ± 0.06 | 0.03 / 0.08 / 0.23 |
| rl | 24 | 6 | +0.12 ± 0.12 | +0.50 ± 0.11 | −0.01 / 0.15 / 0.43 |
| **weighted** | | | **+0.24 ± 0.03** | **+0.27 ± 0.02** | |

- The target is the only star that moves. In rh, every comparison star stays within 0.06 mag.
- **Stack** (`scripts/cutout_stack.py`; `figures/candidates/c157265429_stack_rh.png`): median rh image for
  1929–37.5 (57 plates) minus 1939–52 (218 plates), each plate normalised to its comparison stars.
  - The difference image shows a single hole at the target, Δm = +0.27.
  - The 16–17 mag neighbours in the 2.9′ stamp leave no residual.
  - The 19 comparison stars in the field give +0.01 ± 0.06.
- **Time profile** (`scripts/cutout_lc_plot.py`; `figures/candidates/c157265429_cutout_lc.png`; only the
  series with at least 10 baseline plates, i.e. rh/ac/md):
  - Normal in 1924–25.
  - Already +0.4 by 1929–30.
  - A slow, roughly linear recovery to 0 by 1940.
  - The onset falls in the 1926–28 plate gap. The ingress is therefore ≤ 3 yr and the egress about 10 yr:
    an asymmetric profile.
  - The DASCH pipeline agrees within the errors (+0.2–0.35 in 1929–37). The pooled all-series plot instead
    peaks late (1935–37), but that is an artefact of i and rl, which have only 6 baseline plates each.

**Verdict.** A real single-star dimming (blue plates only, so no colour information) of about 0.3 mag:
- fast onset sometime in 1925–29;
- about 10-yr recovery to the pre-event level by 1940;
- confirmed on the pixels by an independent reduction;
- not a blend, not a local zero-point and not a series artefact.

**Not done.** The Gaia DR3 (RUWE, VarFlag), SIMBAD and VSX checks failed because the CDS hosts reset
through the egress proxy, even though they are allowlisted. It is still open whether this is a known
variable or binary.

Physically, an asymmetric 0.3 mag, decade-long dimming of a G/K-colour star is suggestive of:
- an occultation by a dusty structure (circumstellar or companion disk), or
- dust formation.

Most normal variability classes for such a star would not produce it.

## Memorisation test: leave-one-field-out retrain

**Question.** Each training star is seen many times under different masks. Does the MAE learn a star's *own*
excursions, and so absorb them into the null?

**Setup.**
- Model A = v3, trained with f005p60 (field 3) in its training set.
- Model B = `lofo3`: the identical v3 recipe (`--noleak --tail-frac 0.25 --jitter 0.3,0.3`, 12k steps),
  but with fields 3, 6 and 7 held out.
- Both models score every span window (`--ends` searches, span windows only) of f005p60 (X) and of the
  control fields f330p30 and f110p35 (C), which neither model saw.
- On C, ΔS is pure retrain noise. On X, memorisation predicts ΔS > 0 that grows with S.
- Script: `scripts/memo_test.py`. Results in `results/memo_v3_lofo3.txt` and
  `figures/search/fig_memorisation.png`.

| window S | X: median S_B/S_A − 1 | X: frac B > A | C: median S_B/S_A − 1 | C: frac B > A |
|---|---|---|---|---|
| 1–2 | +2.4% | 0.58 | +0.6% | 0.53 |
| 2–5 | +2.6% | 0.62 | +0.3% | 0.54 |
| 5–10 | +2.4% | 0.63 | +0.1% | 0.54 |
| 10–20 | +6.6% | 0.68 | +0.2% | 0.56 |
| 20–50 | +8.4% | 0.82 | −0.1% | 0.49 |
| > 50 | +18% | 1.00 (6 windows, mostly the candidate) | – | – |

**Findings.**
- **Memorisation is real, small, and grows with event strength.** The trained model's score on a star it
  has seen is lower by about 2–3% for ordinary windows, about 7–9% for S = 10–50 and about 20% for the
  strongest event. This is the κ/variance picture:
  - the predicted mean absorbs part of the event (top windows: D_A/D_B = 0.985);
  - the predictive widens where the star is known to wander (sD_A/sD_B = 1.04);
  - on the control fields both ratios are 1.00–1.01.
- **Thresholds move with it.** The field-3 q99 of the star span-S_max is 32.6 under A and 38.1 under B
  (+17%). On the control fields it changes by +2% and +9% (29.1 → 29.1, 27.5 → 29.9), so part of the +17%
  is retrain noise. Within a field, memorisation lowers both the real events and the threshold, which
  largely cancels in field-relative ranks.
- **Candidate 3:157265429.**
  - Span S_max goes from 90.8 to 112.4.
  - It is rank 1 under both models.
  - Its score relative to the field's 99% threshold rises from 2.78× to 2.95×.
  - As argued, its significance was slightly understated.
- **Stars that memorisation was hiding.** In field 3, the following stars rank much higher under B:

  | star | refmag | S: A → B | rank: A → B | event |
  |---|---|---|---|---|
  | 3:157347176_113112133339 | 13.5 | 22.8 → 50.6 | 16 → 2 | fades by 0.17 mag over 1935–55 |
  | 3:157671535_400193071600218 | 11.3 | 19.9 → 37.7 | 25 → 5 | brightens by 0.10 over 1933–41 |
  | 3:157854983_400203011601708 | – | 17.0 → 36.6 | 9 → 6 | brightens by 0.06 over 1935–55 |

  These are small, decade-long offsets. All overlap 1933–55 in the same field, so a plate-series
  systematic is likely. They have not been vetted yet (`series_check.py`).
- **Injections (completeness at each model's own field threshold, injections with ≥ 10 core detections).**
  - f005p60: A 0.62, B 0.57 (A only 5, B only 0); median S_B/S_A = 1.025.
  - f330p30: A 0.79, B 0.81; median ratio 1.011.
  - f110p35: A 0.68, B 0.68; median ratio 1.008.
  - A memorised *baseline* therefore makes new events in a training field slightly easier to pass that
    field's (lowered) threshold.
  - Our headline completeness numbers were measured on the held-out fields, so they are unaffected.

**Consequence for the archive search.**
- Fields that were never trained on are automatically clean.
- The 13 training fields should be scored by cross-fitting: K-fold over fields, so that each field is
  scored by a model that did not see it.
- Absolute S values from training fields run about 10–20% low at the tail. Field-relative ranks are
  almost unaffected.

### Vetting the three stars surfaced by `lofo3`

Windows are the best `lofo3` span windows. We ran `series_check.py` (`results/lofo3_new_vetting.csv`) and
`vet_plot.py` (`figures/candidates/lofo3_new_vetting.png`), and added a *magnitude-peer control*. That control
takes the same window and the same ±pad baseline and computes the series-weighted shift for every star of
the field. The peers are the stars within 0.6 mag of the target.

| star | refmag / colour | window, D | per-series shifts | peers | verdict |
|---|---|---|---|---|---|
| 3:157347176 | 13.5 / 2.05 | 1935–55, +0.17 | ac +0.70 ± 0.45 (n = 53), rh +0.06 ± 0.05, md −0.06 ± 0.09 | the field drifts +0.07 here; 3% of peers are as large; red peers +0.03 to +0.17 | **not supported**: sparse, very red, carried by one noisy series |
| 3:157854983 | 10.0 / 1.17 | 1935–55, −0.06 | ac −0.11 ± 0.01, ai −0.03 ± 0.01, rh 0.00 ± 0.08; p_homog 7e-4 | median +0.03; none as large | **series artefact** (ac) |
| 3:157671535 | 11.3 / 0.44 | 1933–41, −0.10 | all 6 series negative: rh −0.31, rl −0.28, ai −0.14, md −0.15, ac −0.11, fa −0.10; p_homog 3e-4 | median 0.00; 0 of 41 as large | **pipeline blend artefact**, see below |

**3:157671535 on the pixels** (`cutout_phot.py --comp 9.5 13.5`; 936 cutouts of rh/rl/i/ir/md, 1920–56):

| | own photometry | DASCH pipeline (same plates) |
|---|---|---|
| shift, 1933–41 vs 1925–33 & 1941–49 (weighted over 5 series) | **+0.02 ± 0.02** | **−0.31 ± 0.03** |

The comparison stars are flat on the same plates (rh: sd 0.02).

The mechanism shows in the rh stack (`figures/candidates/c157671535_stack_rh.png`).
- The 1933–41 plates have broader images: every star in the difference image shows a dark core and a
  bright halo.
- The target has a 12.28 mag star at 52″ and 13.8–14.3 mag stars at 27–57″, together about 50% of its flux.
- On broad-PSF plates these merge into the target's isophote, so the pipeline magnitude brightens.
  The predicted ceiling is −0.45 mag if all of them merge fully.
- The coarse series (ac/ai/fa, FWHM 90–130″) are blended at all times, so the apparent change there is only
  about −0.1. The sharp series (rh/rl, 37″) switch between blended and resolved, which gives −0.3.
- `bimodal()` misses this, because it is a gradual PSF-dependent blend rather than two levels.
- Our 14″ aperture, calibrated on comparison stars on each plate, is immune to it.

**Outcome.** Removing the memorisation suppression surfaced three stars. None of them is a real event: one
is a pipeline blend artefact, one a single-series artefact and one is unsupported.

- This is a useful negative. The extra sensitivity of a held-out model mainly lifts long, low-amplitude
  windows, and those are where plate systematics live.
- Vetting must therefore include:
  - the magnitude-peer control;
  - for bright stars with neighbours within about 1′, a PSF-dependent blend check (pixel photometry).

## Vetting upgrades (series_check.py)

The `lofo3` artefacts led to two new tests. Both are in the verdict.

- **`peers()`**: the series-weighted shift of every field star within 0.6 mag of the candidate, over the same
  window and baseline. It gives `peer_z` (robust z of the candidate against its peers) and `peer_frac`
  (fraction of peers with a same-sign shift at least as large). The verdict becomes
  "field-wide systematic" if |peer_z| < 3 or peer_frac > 0.05.
- **`blend_risk()`**: the catalogued neighbour flux within 60″ and 120″ relative to the candidate, and the
  weighted slope of the per-series shifts against the series' median image FWHM (read from the raw light
  curve). A slope of more than 3σ, with the shift shrinking on coarse plates, gives
  "PSF-dependent blend". A neighbour flux within 60″ of at least 0.1 gives
  "multi-series consistent; blend risk: pixel check".
- **`cutout_phot.py --window t0 t1`**: prints own vs DASCH shifts per series and their weighted means. This
  is the pixel check. Note that its baseline is ±max(T, 8) yr, so for slow events it can overlap the recovery:
  3:157265429 gives own +0.15 ± 0.02 vs DASCH +0.22 ± 0.02 with that baseline.

Tests (`results/vetting_checks_test.csv`):

| star | peer_z | nb_flux_60 | psf_slope_z | verdict |
|---|---|---|---|---|
| 3:157265429 | 8.3 | 0.00 | 1.0 | multi-series consistent |
| 3:157602401 | 9.1 | 0.00 | −1.0 | multi-series consistent |
| 3:157671535 | −7.6 | 0.33 | 2.6 | blend risk: pixel check (the pixel check rejects it: own +0.02 ± 0.02 vs DASCH −0.31 ± 0.03) |

The image-size slope alone does not reach 3σ for 3:157671535, because md has a small FWHM but a −0.15 shift
(n = 5). The neighbour-flux flag catches it.

Re-vetting the all-field top 40 (`results/search_all_vetting.csv`) changes one verdict:
- 12:157797356 (D = +0.07, 1925–33) has peer_z 1.8 and becomes a field-wide systematic.
- YZ Cep has peer_z = 42.

Plan for the archive search: `docs/archive_search_plan.md`.

### Candidate 3:157265429: repeat constraint

Using DASCH detections, series-relative, in 3-yr bins:
- **Coverage:** dense in 1925–52 and 1965–90, sparse before 1925 (the star sits at the plate limit, with a
  detection fraction under 5%).
- **Outside the event:** flat within about 0.05.
- **One hint:** 1947–49 at +0.12 ± 0.03 (n = 54). Pixel photometry does not confirm it (+0.02 / −0.02).

Treat the event core (≥ 0.2 mag, about 1928.5–1936.5) as strictly periodic and require no 2-yr overlap with
the dense coverage. Then:
- every period P < 60 yr is excluded, except **P ≈ 30.0–30.25 yr**;
- that period puts the repeats in the Menzel gap (about 1959–66), around 1989–96 (marginal) and around
  **2019–27**;
- otherwise **P ≳ 60 yr**, with the next event in 1988 or later.

Modern surveys (ASAS-SN 2013+, Gaia 2014–17, ZTF 2018+) directly test the P ≈ 30 yr case and the range
P ≈ 81–93 yr.

### Candidate 3:157265429: external catalogues (2026-12-15)

Network: gea.esac.esa.int, irsa.ipac.caltech.edu, mast.stsci.edu, vizier.cfa.harvard.edu and the STScI S3
bucket were added to the environment. CDS (VizieR, SIMBAD) is still unusable: connection resets, then a
"Page unavailable" page. The CfA VizieR mirror answers but reports "Postgres connect error". **VSX and SIMBAD
are therefore still unchecked.** Data are in `results/c157265429_external/`; the figure is
`figures/candidates/c157265429_modern.png`.

**Identity.** Gaia DR3 428296445162849920 = TIC 403341353, 0.5″ from the DASCH position. There are no other
Gaia sources brighter than G = 19 within 11″.

| quantity | value |
|---|---|
| parallax | 6.825 ± 0.010 mas → **d = 146.5 pc** |
| G, BP−RP | 12.00, 1.14 → M_G ≈ 6.2 |
| GSP-Phot | Teff 5016 K, log g 4.57, [M/H] −0.12, R 0.75 R☉, A_G 0.18 |
| FLAME | M 0.84 M☉, L 0.32 L☉ |
| type | **K4–5 V dwarf** |
| RUWE, non_single_star, ipd_frac_multi_peak | 0.88, 0, 0: no astrometric or resolved companion |
| RV | −16.5 km/s |
| Gaia variability | VARIABLE: σ_G 0.022 mag (errors 0.001), skew +1.15 |
| 2MASS / AllWISE | K−W1 0.05, W1−W2 −0.04, W2−W3 +0.04 (W3 S/N 29); W4 S/N 2.6 |

- **No infrared excess:** W3 rules out warm dust above about 0.1 mag at 12 µm.
- **Gaia epochs:** the faint excursions cluster at 2015.74 and 2017.36 (under 1 day each, about 0.06 mag in G).
  ΔBP/ΔRP = 1.43 with d(BP−RP)/dG = +0.37: redder when fainter. That is spot-like (about 1.3–1.5 for cool
  spots on a K dwarf), not ISM-like (about 1.7) and not grey.
- **TESS:** SPOC 2-min data in S57, 58, 77, 78, 84 and 85. Two clues to youth:
  - a 2-min target, i.e. proposed;
  - it has CDIPS light curves, so it is a candidate member of a cluster or young association (group not yet
    identified).
  - **P_rot = 3.95 ± 0.06 d** in every sector, with spot modulation of 3–6% peak-to-peak. There are no
    significant flares or dips.
  - Gyrochronology (Barnes 2007, (B−V)₀ ≈ 0.9): about 50 Myr if the star is on the slow sequence. Either way
    it is ≲ 150 Myr. **The star is a young, active K dwarf.**
- **ZTF g, 2018–25, field 806**, against two comparison stars of g ≈ 12.6–12.7 (both flat within
  ±0.01–0.02):
  - yearly target minus comparisons: +0.04 (2018), −0.04 (2021), **+0.065 (2025)**;
  - so there is real multi-year variability of about 0.1 mag in g today, currently fading.

**Interpretation.** The 1930s event was a 0.3–0.4 mag B dimming with a fast onset and a slow, about 10-yr
recovery. On a ≲ 150 Myr K dwarf with P_rot = 4 d, the most economical explanation is **a large, long-lived
starspot / activity episode**: a magnetic "grand maximum" of spot coverage.
- Today's multi-year 0.1 mag (g) excursions and the spot-like colour behaviour are the same phenomenon at
  smaller amplitude. Spot contrast is larger in B than in g, so the factor-of-3 gap in amplitude is
  narrower than it looks.
- Harvard-plate studies of BY Dra stars found decade-scale excursions of a few tenths of a magnitude.

A dust occultation (J1407-like circumsecondary disc) is **not excluded**, but nothing supports it:
- no IR excess;
- no companion signature;
- the Hill-sphere argument needs P ≳ 130 yr.

The 1930s colour would decide between the two, but blue-only plates cannot give it.

**Consequences for the search.** Young active stars are a natural source of decade-long, 0.1–0.4 mag "events"
in DASCH. They should be **flagged in vetting**: Gaia VARIABLE plus a CMD position at or above the main
sequence, and a TESS rotation period ≲ 10 d. They should not be counted as anomalies, but kept as a separate
astrophysical class (century-long activity records).

## Phase 1, first fields (15 Dec 2026, JST evening)

**Calibration gate (first 3 new fields, v4_all).** Span-window tail fractions of 2S at the χ²₁ 0.95/0.99/0.999
points: pooled 0.049 / 0.015 / 0.004 vs 0.043 / 0.012 / 0.003 for the v4 held-out reference
(results/p1_gate_first3.txt). f111m18 is the heavy one (0.057 / 0.019 / 0.005); f104m08 and f280m03 match the
reference. Passed; kept v4_all. Search costs ≈ 3.2 s/star; two claim-locked drivers (one with `--reverse`) share
the list.

**Veto fix.** In f104m08 the long head/tail windows (1885–1929, 1945–1990) are field-coherent in *both* signs
(excess long-term variance, not a shift). `apply_veto` removes any window ≥ 50 % covered by a vetoed one, so
those windows vetoed every short window and the field produced no candidates at all. Coherence is
scale-specific: with `scale=4` a vetoed window only vetoes windows ≥ ¼ of its length
(`candidates.py --veto-scale 4`, used for all phase-1 fields; earlier results unchanged).

**First recovered event: a Be-star disc episode (f111m18, star 58382895).**
- Search: 1933.0–1937.0 span, D = −0.21 mag, S = 70.7, 4.8× the field q99, 174 good points.
- Series: all 8 series brighter (−0.08 … −0.30); χ²_homog = 20/7; peers flat (peer_z −4.8);
  neighbours −0.035; no catalogued flux within 60″.
- Own cutout photometry (973 plates, 14 comparison stars 10.5–13.5 mag; the plane field gives a poor
  plate fit, median fit_sd 0.42): yearly medians follow DASCH, −0.15…−0.2 in 1933–37, already ≈ −0.12 in
  1929–30, back to 0 from 1937.5; comparison stars flat. The ±8 yr window summary dilutes this to
  −0.10 ± 0.02 because its baseline includes the bright 1929–32 years.
  figures/candidates/p1_c58382895_cutout_lc.png.
- Gaia DR3 2931536116944782464 (0.23″): G 10.89, BP−RP 0.35, parallax −0.36 ± 0.17, RUWE 10.3.
  ESP-ELS class **beStar** (p = 0.97), Hα EW −11.0 ± 0.2 Å; ESP-HS Teff 14 600 ± 550 K, type B,
  A₀ ≈ 1.0.
- Reading: a several-year brightening of 0.1–0.2 mag is the standard photometric signature of a Be
  decretion disc building up (seen at low/intermediate inclination the disc adds continuum). Real
  astrophysical variability of a known class, not a new phenomenon; it validates the pipeline on a field it
  never trained on.
- The second star in the list, 58076330 (1933–41, D = −0.09, 20′ away), is also a Gaia ESP-ELS beStar
  (p = 0.68, Hα EW −14 Å). Not a colour systematic: in the same 1933–37 window the 122 blue stars
  (colour < 0.3) have median D = −0.001, as in every other colour bin; the two Be stars are the outliers
  (z = −14, −4.4).

**New vetting step: Gaia class.** `scripts/gaia_class.py` attaches the brightest Gaia DR3 source within 5″ and
a `known_class` (be_star / emission_line / gaia_variable:<class> / active_dwarf_candidate). It now runs in
`scripts/p1_candidates.sh` after series vetting, so known classes are labelled, not reported as anomalies.

## Phase 1 search complete (50 fields, 9451 stars; 16 Dec 2026, 00:45 JST)

**Calibration, all 50 fields** (results/p1/gate_all50.txt). Pooled span tail fractions 0.047 / 0.014 / 0.0038
(reference 0.043 / 0.012 / 0.003). There is a clear trend with Galactic latitude:

| \|b\| | fields | stars | 0.95 | 0.99 | 0.999 |
|---|---|---|---|---|---|
| 0–5° | 13 | 4062 | 0.051 | 0.016 | 0.0047 |
| 5–15° | 12 | 2428 | 0.050 | 0.015 | 0.0041 |
| 15–40° | 13 | 2138 | 0.042 | 0.012 | 0.0029 |
| 40–90° | 12 | 823 | 0.032 | 0.008 | 0.0018 |

Crowding adds non-Gaussian excursions (blends, misidentifications) that the null, trained on mostly
intermediate-latitude fields, does not fully model; at high latitude the null is conservative. Candidate
thresholds are per field (q99 of S_max), which absorbs this.

**Candidates.** 250 vetted (top 5 per field, `scripts/p1_candidates.sh`). Verdicts: single series 70,
series-inconsistent 59, too few detections 52, blend/misID 23, multi-series consistent 21, fades carried by
non-detections 24, field-wide 1. Above 1.5× the field q99 only two survive the cascade, and both are Gaia
ESP-ELS Be stars:
- f111m18 58382895, 1933–37, −0.21 mag (pixel-checked, see above);
- f044p57 155551426, 1919–23, −0.21 mag, multi-series consistent (4 series, shift −0.13 ± 0.02,
  differential vs neighbours −0.15 ± 0.03, peers flat).
Below 1.5× q99 the multi-series-consistent list is at the noise level and partly known Gaia variables (LPV,
RS CVn, ECL, δ Sct/γ Dor). **No unexplained anomaly in 50 fields.**

**The dominant false positive: low-resolution patrol series.** The largest scores (S up to 279, 14× q99) are
2–3 mag "brightenings" with the bimodal signature of a misidentification. In every case the bright level
comes only from the coarse patrol series, while the fine series on the same dates show the normal level:

| field / star | window | bright level only in | normal level in |
|---|---|---|---|
| f084p47 146368779 | 1949–57 | fa 54, ai 23, ka 4, ke 2 (+ac 9) | ac 16, rh 10 |
| f015p78 166944340 | 1949–53 | fa 48, kb 22, ka 18, ke 7, ai 5 | ac 24, rh 11, ir 2 |
| f053p85 168672858 | 1949.5–50 | ka 36, kb 12 | ac 4, ir 4 |
| f164p31 128024471 | 1953–61 | ai 21, fa 17 | fa 4 |
| f359p64 160587553 | 1965–73 | dnr 18, dny 17 | dnb 15 |
| f094p13 103224333 | 1941–45 | ai 22, bi 10, fa 9 | ir 42, ac 40, ai 19, fa 20 |

These are the Harvard patrol cameras of 1949–61 (fa, ai, ka, kb, ke) and the Damon red/yellow plates (dnr,
dny); a brighter neighbour inside their large images is matched to the target. The bimodality test already
rejects them. A model-level fix would be a per-(star, series) offset or excluding these series for stars
with a neighbour within the series PSF.

**Fixes in this pass.** `series_check.neighbours` crashed for candidates with no good detection near the
window (f222p69); `gaia_class.py` now uses one joined query per star (the Gaia archive was taking ~50 s per
query at night).

## Phase 1: injection completeness and an occurrence-rate limit (16 Dec, ~04:30 JST)

**Set-up** (`scripts/p1_inject.py`):
- One field per (|b|, Dec) cell, the one with the median star count: 12 fields.
- Box dimmings were injected into up to 120 stars per field (932 in total). Depth is log-uniform in
  0.1–1.5 mag and duration log-uniform in 0.5–20 yr.
- Each injected field was re-scored with v4_all exactly as in the search (`--noleak --ends`).
- A detection means the injected star's S_max over its span is above the clean field's q99, i.e. the
  candidate threshold.

**Completeness** for injections with ≥ 10 good detections inside the window (580 of 932):

| depth \ duration | 0.5–1 yr | 1–2 | 2–5 | 5–10 | 10–20 |
|---|---|---|---|---|---|
| 0.10–0.20 mag | 0.00 | 0.00 | 0.17 | 0.18 | 0.25 |
| 0.20–0.35 | 0.57 | 0.44 | 0.63 | 0.59 | 0.54 |
| 0.35–0.6 | 0.67 | 0.85 | 0.86 | 0.87 | 0.78 |
| 0.6–1.0 | 0.80 | 0.93 | 0.95 | 0.93 | 0.92 |
| 1.0–1.5 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |

- Overall completeness is 0.66.
- Per field it ranges from 0.56 (f129m36, |b| < 5°) to 0.92 (f111p66). It tracks q99: crowded plane fields
  have q99 ≈ 25–36, high-latitude fields ≈ 9–11.
- Only 62% of injections land on ≥ 10 good plates. The rest are short windows (median duration 1.5 yr vs 3.4 yr overall) or fall in sparse epochs; 35% of them
  lie in the 1953–68 "Menzel gap".

**Limit.** The search found zero unexplained events among N = 9451 stars (the 50 phase-1 fields,
1885–1990). With c the completeness over all injections, gaps included, the 95% Poisson bound on the
fraction of stars with at least one such event in the century is f < 3 / (N c):

| depth | duration 0.5–2 yr | duration 2–20 yr |
|---|---|---|
| 0.1–0.2 mag | c = 0.01, none | c = 0.16, f < 2.0e-3 |
| 0.2–0.35 | c = 0.17, f < 1.8e-3 | c = 0.46, f < 6.8e-4 |
| 0.35–0.6 | c = 0.31, f < 1.0e-3 | c = 0.64, f < 5.0e-4 |
| 0.6–1.0 | c = 0.46, f < 6.9e-4 | c = 0.79, f < 4.0e-4 |
| 1.0–1.5 | c = 0.46, f < 6.9e-4 | c = 0.85, f < 3.7e-4 |

In words: fewer than about 1 in 2000 stars (DASCH B ≈ 10–14, all latitudes) show an unexplained multi-year
dimming of ≥ 0.35 mag over the century. The bound is ≈ 1 in 1500 for ≥ 0.2 mag, and roughly 1 in 500 for
0.1–0.2 mag.

Caveats:
- The completeness is measured before the vetting cascade. Injected events are achromatic and
  series-coherent, so they would pass the series tests. A real event on a star with a blend flag could
  still be rejected.
- The injections are boxes. Smooth or slowly ramping events are detected somewhat less often (see the
  shape study).
- The cells are weighted equally, while the real star counts are dominated by |b| < 15°.

**Final candidate pass.** The full table (250 rows, `results/p1/p1_all_vet.csv`) has the same verdicts as
before. Two more stars carry labels:
- A third Gaia Be star, f010p68 162772127: 1973–90, −0.08 mag, 0.84× q99, verdict "field-wide".
- f158p61 158256148: 1965–81, −0.39 mag, 1.04× q99, peer_z −18, "multi-series consistent; blend risk", no
  Gaia class. It is not astrophysical:
  - The star sits at 12.2 in i, rh, rl and md, and the fine ir plate of 1972 also reads 12.34.
  - Only the Damon dnb and dny plates read 11.3 during 1968–80. dnr at the same epoch reads 12.2.
  - dnb is back at 12.2 after 1982.
  - The coarse patrol series (ac, ai, fa) read ≈ 11.7 at all epochs, the same blend in a large PSF.

  This is the Damon form of the patrol misidentification above. Here dnb and dny are bright and dnr is
  normal, the opposite pairing to f359p64, and the bright level switches off with the 1981 plate
  solutions. "Multi-series consistent" counts dnb and dny as independent series, but they are one Damon
  camera network. The series check should group dnb/dnr/dny, as it should the patrol cameras.

## Cross-fitting the 11 training fields (16 Dec, 04:25–08:50 JST)

**Models** (`scripts/crossfit.sh`):
- Each fold model is the v3 recipe (12k steps) plus the v4 g head (4k steps).
- It is trained on one fold plus the two validation fields:
  - fold A = kic846, f100p20, f285p15, f320p50, f255p40, f350p60;
  - fold B = yzcep, f005p60, f045p45, f270p60, f020p30.
- Each model then scores the other fold.
- Training took 59 + 56 min and the two searches ran in parallel for 90 min.

**Calibration** (`results/cf/gate.txt`; span windows, nominal 0.05 / 0.01 / 0.001):

| field | stars | 95% | 99% | 99.9% |
|---|---|---|---|---|
| pooled, 11 fields | 2844 | 0.053 | 0.017 | 0.0048 |
| worst: f285p15 (\|b\| = 15°) | 250 | 0.076 | 0.028 | 0.0092 |
| best: f020p30 | 119 | 0.033 | 0.008 | 0.0016 |
| ref.: v4 on held-out | 418 | 0.043 | 0.012 | 0.0032 |
| ref.: phase 1, 50 fields | 9451 | 0.047 | 0.014 | 0.0038 |

- Each fold model saw only about half the data, so a slightly hotter tail is expected.
- The pooled values are close to those of the |b| < 5° phase-1 fields.
- Candidate thresholds are per field, so this is absorbed.

**YZ Cep (positive control) under a model that never saw it:**
- It ranks #1 of 186 with span S = 152.6, against 31.7 for the next star.
- The window is 1925–41 with D = +0.77, matching Liu 2026 (1924–40).
- Its best window overall is the head window 1885–1925 (S = 177, D = −0.78): the complement of the dimming,
  which also fits because the model's baseline sits between the two levels.

**A vetting bug found with YZ Cep.**
- `series_check.verdict` called YZ Cep "blend/misID: two levels" in both windows:
  - in the span window, the depth varies through the event, so the in-window plates sit at two levels;
  - in the head window, the post-1941 recovery puts ≥ 10 out-of-window plates at the window's level.
- In the span window all 6 series are fainter at > 2σ (ac +0.92, rh +1.01, mc +1.08, md +0.68, ai +0.55,
  i +0.40) and the detection fraction collapses (z = −34). This is the published event.
- **Fix:** strong coherence across independent telescopes (≥ 3 series at 2σ with the same sign, and all but at
  most one series) now overrides the two-level test. The span window then reads "multi-series consistent"
  (`results/cf/yzcep_span_vet.csv`).
- **Effect on earlier results:** every other "two levels" candidate in phase 1 and the cross-fit has at most
  2 coherent series, so no verdict changed (`scripts/rebimodal.py` re-applies the rule to an existing table).
  Nothing YZ Cep-like was hidden.
- I also tried a simultaneity statistic, `bm_mixed_frac`: the fraction of in-window detections in years where
  both levels coexist.
  - It separates a box event's recovery from a blend.
  - The patrol-camera misIDs (f084p47, f015p78, f164p31) also score low (0.0–0.19), because the fine series
    barely overlap those years.
  - It is therefore reported but not used.
- The candidate list still shows YZ Cep through its head window, now labelled "PSF-dependent blend". Still to
  do: when a span window has S ≥ 0.8 S_best, vet the span window, which is the natural description of a
  box event.

**Training-field candidates** (`results/cf/cf_all_vet.csv`, 55 vetted):
- Verdicts: two levels 16, too few detections 9, single series 8, series-inconsistent 8, non-detection
  fades 8, multi-series 5 (+1 blend risk), PSF blend 1.
- Apart from YZ Cep, the multi-series list is near threshold (0.57–1.14× q99) and includes 157265429.

**3:157265429 (yesterday's field-3 candidate) has a Gaia identity.**
- The Gaia DR3 query that failed before now works: source 428296445162849920 at 2.3″, G = 12.00,
  BP−RP = 1.14, parallax 6.825 ± 0.010 mas (146 pc), RUWE 0.88.
- GSP-Phot gives Teff = 5016 K and log g = 4.57; ESP-HS gives type K. M_G = 6.2, so this is a K2–K3 main-sequence
  dwarf, not a giant.
- `phot_variable_flag` = VARIABLE. The classifier's best class is RS, with a very low score (0.003). There is
  no Hα emission (EW +0.03 Å).
- Under the cross-fit null its score is only 1.07× the field q99, against 2.0–2.9× under v1/v3/lofo3. The
  v4 g head absorbs shared-level offsets, which shrinks S for slow, low-amplitude events.
- Interpretation: a nearby, Gaia-variable K dwarf makes **magnetic activity** the mundane explanation.
  - Spot cycles in active K dwarfs (BY Dra / RS CVn-like) produce decade-scale B-band changes of
    0.1–0.3 mag, with asymmetric rise and decay.
  - This now outranks the dusty-occulter reading in the plate-level section above. The event is real on
    the pixels, but it is probably stellar activity, not an anomaly.
  - What would tell them apart: a Gaia epoch light curve or TESS rotation/flares (activity), or a colour
    change. Spots redden only weakly in B−V; grey dust is achromatic.

## Phase 2a: 204 more fields (16 Dec 14:16 – 17 Dec 15:55 JST)

**Run.** 204 fields from `archive_fields.py --prefix p2 --per-cell 17 --seed 2` (12 cells of |b| x Dec, ≥ 3°
from each other and from the 63 earlier fields; list in `results/p2/p2_fields.csv`). Same pipeline and the
same frozen v4_all null as phase 1: pull → plate model → MAE → window search → candidates (top 5 per field)
→ series vetting → Gaia class → disk cleanup (`scripts/p2_post.sh`). 37,346 stars in the tables, 35,321
searched (median 140 per field, 47–600), ~133 M rows. No failed stage. Wall time ~26 h, including two
container restarts (17:31 and 10:14 JST; only in-flight jobs were lost and rerun) — the container is
reclaimed when no background task is running, so a keep-alive waiter must always be up.
Search speed ~40–58k rows/min per process with two processes on 4 cores; the dense plane fields came first.

**Fixes during the run.**
- `gaia_class.py`: a failed TAP query (ESA archive 503) used to be written as "no Gaia match"; now it writes
  nothing and the field is retried. Cleanup no longer waits for Gaia.
- `disk_guard.sh`: pauses the download driver below 12 GB free (it never triggered; minimum 28 GB).

**Calibration** (`results/p2/gate.txt`; span-window tail fractions at the χ²₁ 95/99/99.9% points, nominal
0.05/0.01/0.001):

| set | stars | 95% | 99% | 99.9% |
|---|---|---|---|---|
| reference (v4 held-out) | 418 | 0.043 | 0.012 | 0.0032 |
| phase 2a pooled | 35,321 | 0.051 | 0.016 | 0.0052 |
| \|b\| 0–5° | 12,783 | 0.060 | 0.022 | 0.0077 |
| \|b\| 5–15° | 11,673 | 0.052 | 0.017 | 0.0049 |
| \|b\| 15–40° | 6,861 | 0.043 | 0.012 | 0.0034 |
| \|b\| 40–90° | 4,004 | 0.033 | 0.008 | 0.0018 |

A clean latitude trend: the null is conservative at high latitude and too narrow in crowded fields. The worst
fields are the bulge fields near the Galactic centre (f270m31: 0.16/0.091/0.051; f271m27, f278m38, f274m24,
f281m35), i.e. crowding/blending, which the hierarchical model does not describe. The per-field q99
threshold absorbs it for candidate selection (it is set by the field's own stars), at the cost of
completeness there.

**Instrument families in the vetting.** All four of the deepest "multi-series consistent" phase-2
candidates were brightenings carried only by the Damon patrol cameras (dnb/dnr/dny, 1969–1990), the same
artefact as f158p61 in phase 1. `series_check.py` now maps dnb/dnr/dny (and dsb/dsr/dsy) to one family and
requires ≥ 2 families at 2σ (`n_families_2sig`; `scripts/refamily.py` applies it to existing tables).
Effect: p2 5 verdicts → "single instrument family (Damon patrol)", p1 4 (including f158p61 158256148, now
caught automatically), cf 2 (both f270p60, 1969–73). YZ Cep is unaffected (no Damon series); re-applying the
verdict to the per-field cf tables also brings them to the v2 verdicts (YZ Cep 1925–41 multi-series
consistent).

**Candidates** (`results/p2/p2_all_vet.csv`; 1020 vetted = top 5 of 204 fields; 436 above the field q99,
of which ~1% of stars by construction):

| verdict (excess ≥ 1) | n |
|---|---|
| blend/misID: two levels | 94 |
| series-inconsistent | 78 |
| single series | 74 |
| too few detections per series | 65 |
| fade carried by non-detections (± detections at baseline) | 77 |
| multi-series consistent (+1 blend risk) | 36 |
| single instrument family (Damon) | 5 |
| field-wide / local zero-point / PSF blend | 7 |

Of the 36 multi-series survivors, 20 are known Gaia classes (6 LPV, 5 Be, 4 RS, 2 ECL, 1 BE|GCAS, 1
solar-like, 1 DSCT). The 16 unexplained are all shallow: |D| = 0.07–0.23 mag, excess 1.0–2.7, windows
0.5–51 yr, no preferred epoch. **No unexplained survivor is deeper than 0.35 mag in phase 1 or 2a.**
The top score of the run (f348p66 161690698, 17.7× q99, −3.2 mag for half a year in 1950) is a misID that
the two-level test catches. A Gaia YSO (f086p09 97795899, +5.2 mag 1929–37) is a fade carried by
non-detections with only 4 good detections — plausible for a UX Ori-type star, but not testable here.

**Occurrence limits (provisional, phase-1 completeness):** with N = 9,451 + 35,321 = 44,772 stars and
f < 3/(N c̄): ≥ 2 yr, 0.6–1.0 mag f < 8.5e-5; 0.35–0.6 mag f < 1.0e-4; 0.5–2 yr, 0.6–1.0 mag f < 1.5e-4.
Shallow bins (< 0.35 mag) are not zero-event bins any more (16 unexplained survivors). Injections on 24
phase-2 fields (2 per cell, `p1_inject.py select p2 2`) are running to replace the phase-1 c̄.

## Phase 2a: injection completeness and final limits (17 Dec, 19:40 JST)

Box fades were injected into 24 phase-2a fields, two per cell, 1949 injections in all (`results/p2/p2_inj*`).
They were scored the same way as phase 1: a fade counts as detected when its span S_max exceeds the clean
field's q99.

- Completeness over injections with ≥ 10 good rows in the window is **0.57**; phase 1 was 0.66. The loss sits
  in the crowded fields, where the null is miscalibrated and so pushes the per-field q99 up. Examples:
  f051p63 (q99 = 160) has c = 0.23 and f085p36 (q99 = 95) has c = 0.24. The |b| > 40° fields have c = 0.71–0.96.
- Because of this, c is measured per |b| band from the p1 and p2 injections together (2881 injections).
  It is then weighted by the number of stars searched in each band:
  0–5° 16,845; 5–15° 14,101; 15–40° 8,999; 40–90° 4,827; N = 44,772.
  The expected number of detections is μ(f) = f Σ_b N_b c_b, which gives f95 = U_k / (N c̄).
  c is taken over all injections, so missing plate coverage counts as a miss.
- The 17 unexplained multi-series survivors (|D| 0.07–0.23 mag) are counted as real events in their bins,
  which is conservative. Windows longer than 20 yr lie outside the injected range and are not counted.

| depth [mag] | 0.5–2 yr: c̄, k, f95 | 2–20 yr: c̄, k, f95 |
|---|---|---|
| 0.1–0.2  | 0.045, 2, 3.1e-3 | 0.15, 8, 2.2e-3 |
| 0.2–0.35 | 0.15, 1, 6.9e-4  | 0.40, 1, 2.7e-4 |
| 0.35–0.6 | 0.28, 0, **2.4e-4** | 0.57, 0, **1.2e-4** |
| 0.6–1.0  | 0.40, 0, **1.7e-4** | 0.67, 0, **1.0e-4** |
| 1.0–1.5  | 0.39, 0, 1.7e-4  | 0.79, 0, **8.5e-5** |

These limits are about 15% looser than the provisional ones, which used the phase-1 c̄. Most of the new stars
are at low |b|, where completeness is lower. The limits are still 4× tighter than phase 1 alone
(phase 1, 2–20 yr: 4.0e-4 at 0.6–1 mag, 5.0e-4 at 0.35–0.6 mag).
The binomial standard error on c̄ is 0.02–0.04, i.e. 4–8% on f95. Completeness counts only the detection
stage; the vetting cascade's own losses are not yet injected.
Script: `scripts/rate_limit.py`; output: `results/limits.{txt,csv}`.

## Vetting completeness (17 Dec, 21:00 JST)

`scripts/inject_vet.py` re-creates the injections of all 36 injection fields exactly, using the same seed and
star list; it checks them against the saved truth. It re-fits the star parameters as the search did and runs the
full `series_check` cascade plus `verdict()` on each detected injection's best span window.
- **Coverage:** 1149 detected injections. The vetted window overlaps the true event for 94.5% of them.
- **Top-5 cut:** only the top 5 stars per field are vetted, and 6 of the 557 stars above q99 fall outside it.
  Applied to the injections, the cut costs 0.3% of detections.

Fraction of detected injections per verdict:

| depth [mag] | n | multi-series consistent | single series | two levels | non-det. fade | series-inconsistent | other |
|---|---|---|---|---|---|---|---|
| 0.1–0.2 | 79 | 0.51 | 0.10 | 0.01 | 0.03 | 0.15 | 0.20 |
| 0.2–0.35 | 186 | 0.52 | 0.23 | 0.01 | 0.01 | 0.16 | 0.07 |
| 0.35–0.6 | 271 | 0.55 | 0.30 | 0.00 | 0.00 | 0.09 | 0.06 |
| 0.6–1.0 | 309 | 0.36 | 0.22 | 0.16 | 0.14 | 0.07 | 0.05 |
| 1.0–1.5 | 304 | 0.19 | 0.14 | 0.30 | 0.29 | 0.04 | 0.04 |

**Vetting, not detection, sets the completeness.**
- **Deep fades** lose the star below the plate limits, which gives "fade carried by non-detections".
- **Misaligned windows** trip the two-level test: undimmed plates fall inside the window, or dimmed plates fall
  outside it. The coherence override rescues only events seen by most series.
- **Single-series coverage** costs 10–30% at all depths.

**Final limits** (`results/limits.{txt,csv}`; `rate_limit.py` now uses detection = above q99 and top 5, and
survival = "multi-series consistent" on a window overlapping the injection). The table gives f95 with vetting
losses; the detection-only value is in brackets.

| depth [mag] | 0.5–2 yr | 2–20 yr |
|---|---|---|
| 0.2–0.35 | 1.4e-3 (6.9e-4) | 5.5e-4 (2.7e-4) |
| 0.35–0.6 | 6.2e-4 (2.4e-4) | **2.1e-4** (1.2e-4) |
| 0.6–1.0 | 8.8e-4 (1.7e-4) | **2.4e-4** (1.0e-4) |
| 1.0–1.5 | 1.1e-3 (1.7e-4) | 4.3e-4 (8.5e-5) |

The detection-only numbers are not valid limits, because rejected candidates are not all shown to be artefacts.
The main routes to tighter limits:
1. Vet a window refitted to the event's edges, not the best grid window.
2. Use pixel photometry for fades carried by non-detections.
3. Relax the single-series rule when one family covers the whole window with high S/N.

The earlier "provisional" numbers (8.5e-5 etc.) did not include vetting losses and are superseded.
