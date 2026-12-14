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
   Fix: proper log-normal priors on every hyper-scale.
4. Compute: 2.36M rows; one L-BFGS step takes about 0.4 s on 4 CPU threads (JAX, float64).
