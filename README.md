# dasch-century

Century-scale stellar variability in the Harvard **DASCH** photographic plate archive (≈1885–1990),
using a hierarchical model of plate systematics with censored (upper-limit) likelihoods, and
learned representations later on.

> **Status (2026-12-14):** early research code. Data access, baseline statistics, the hierarchical
> null model and the event scan are implemented and being validated on two test fields.
> See [`docs/notes.md`](docs/notes.md) for the running log.

## Science question

What varies on decade-to-century timescales? Examples: secular dimmers, slow novae, long-period
dippers, state changes, vanishing sources. Only plate archives have the baseline. The obstacle is
plate systematics (emulsions, plate series, the 1953–1968 "Menzel gap", defects, blends), which
create false trends at the 0.1–0.2 mag/century level.

**Closest prior work:** Liu 2026 ([arXiv:2612.10405](https://arxiv.org/abs/2612.10405)) ran a
heuristic search of 218,695 DASCH stars for 12–20 yr dimmings. It recovered 43–59% of injected
events and found one survivor, YZ Cep. We use it as the benchmark and YZ Cep as the positive
control. What this project adds: plate-level latents fitted jointly with the stars, an explicit
censoring and dropout model, and, later, self-supervised representations for anomaly search.

## Model

For star $i$ on plate (solution) $p$, with $\tau_p = (t_p-1940)/100$:

$$
\mu_{ip} = a_i + b_i\tau_p + z_p + k_p(r_i-\bar r) + c_p(\chi_i-\bar\chi),\qquad
\sigma^2_{ip} = e^2_{ip} + s_i^2 + v_p^2
$$

- **Good detections:** $\log(1-\pi_{ip}) + \log t_5(m_{ip}\mid\mu_{ip},\sigma_{ip})$
- **Censored rows** (non-detections at $L=\ell_p$, and `CLOSE_TO_LIMITING` detections at
  $L=\ell_p-0.5$, because that flag is a cut on the *observed* magnitude):
  $\log\big[\pi_{ip} + (1-\pi_{ip})\,\Phi\big((\mu_{ip}-L_{ip}-\Delta)/s\big)\big]$
- **Dropout:** $\pi_{ip}=\sigma(\alpha_p+\beta_i)$. Even on plates 1–2 mag deeper than the star,
  about 11% of rows are non-detections (matching failures, defects, source splitting).
- **Priors:** plate parameters are drawn around series-level means; every hyper-scale has a
  proper prior (otherwise the MAP funnel degenerates); the secular slopes get a sparse Cauchy prior.
- **Gauge:** with relative photometry, $b$ and $a-r$ are only defined up to
  $\mathrm{span}\{1,\chi,r\}$. They are projected onto its orthogonal complement.
- **Inference:** MAP by L-BFGS (JAX), then a Laplace error on $b_i$ from the per-star Fisher block.

**Event scan** (`events.py`): a censored matched filter over box events
$\Lambda_i=\max_{t_0,T,D}\sum_{p\in W}[\ell_{ip}(\mu_{ip}+D)-\ell_{ip}(\mu_{ip})]$, computed with
cumulative sums. Includes injection–recovery whose detection of the dimmed star follows the fitted
selection function (soft threshold at the plate limit, near-limit flags).

**Joint event + null fit** (`joint.py`): per star, with the plates frozen, a profile likelihood ratio
$\Lambda^{\rm joint}_i=\max_{\theta,D,e_0,e_1}\log p(\cdot\,|\,\text{event})-\max_\theta\log p(\cdot\,|\,\text{null})$
for a box $\mu\to\mu+D\,\mathbb 1[e_0\le t<e_1]$. The star parameters $\theta$ are re-fitted with the
event, so the null terms can no longer absorb it.
- **Continuous parameters:** Levenberg–Marquardt on a Gauss–Newton Hessian through the per-row latents.
- **Edges:** the likelihood is piecewise constant in the edges, so they are profiled exactly over the
  star's inter-night intervals. The reported edge is the posterior mean, with posterior sd
  $\sigma_e^2=\sum_k p_k(\bar t_k-\langle e\rangle)^2+\sum_k p_k w_k^2/12$.
- **Depth error:** $\sigma_D^2=\sigma^2_{\rm sandwich}+\mathbf c^\top K\mathbf c+\sigma^2_{\rm edge}$.
  - The sandwich $H^{-1}MH^{-1}$ uses per-row scores clustered by night.
  - $K$ is the residual drift kernel fitted on the field by `noise.py`.
  - $\mathbf c=[H_{\rm GN}^{-1}J_\mu^\top{\rm diag}(h_\mu)]_D$ is the linear response of $\hat D$ to a
    magnitude shift of each row.

## Layout

```
src/dasch_century/
  pull.py        # download DR7 light curves for a cone (daschlab public API)
  prep.py        # raw JSON -> columnar parquet with the censoring scheme
  baseline.py    # step-3 robust statistics (ensemble zero-points, slopes, change points)
  hiermodel.py   # hierarchical plate + star model with censoring and dropout (JAX)
  events.py      # censored matched-filter event scan + injection-recovery
  noise.py       # lagged residual covariance -> drift kernel used in the depth errors
  joint.py       # joint event + null profile fit, exact edge posteriors, calibrated depth errors
  mae.py         # likelihood-native masked autoencoder (learned null) + EP Gaussian-process baselines
  mae_search.py  # anomaly search with the MAE as learned null: windowed shift test, injection-recovery
scripts/
  run_field.sh   # pull -> prep -> fit -> scan for one field
  candidates.py  # learned-null candidate list: coherence veto, per-field thresholds, flags
  series_check.py# candidate vetting: plate-series, deep-plate detection fraction, neighbours, blends
  vet_plot.py    # residuals by plate series for vetting
  recal.py       # per-field empirical-Bayes recalibration of search outputs (shared-level variance)
  shape_figures.py # injection-recovery by event shape, joint fit vs MAE versions
  exploration/   # first-contact scripts (API smoke test, KIC 8462852 slopes)
results/         # small summary tables (CSV)
docs/notes.md    # running research log
docs/mae.md      # MAE design, results and learned-null search
```

## Quickstart

```bash
pip install -e .
scripts/run_field.sh 301.5644 44.45685 1800 14.0 data/field_kic846
```

Data access: the public DASCH API (`api.starglass.cfa.harvard.edu`) needs no key. Expect about
1 s per light curve, and keep it polite: 4 concurrent requests. Raw data and model outputs go to
`data/` and `out/`, which are git-ignored.

## Test fields

| field | centre | stars | purpose |
| --- | --- | --- | --- |
| `field_kic846` | KIC 8462852, r=0.5°, B<14 | 458 | Schaefer/Hippke debate; null calibration |
| `field_yzcep` | YZ Cep, r=0.5°, B<13.5 | 195 | positive control (Liu 2026 dimming 1924–1940) |

## References

- Williams 2025, DASCH DR7 overview, [arXiv:2501.12977](https://arxiv.org/abs/2501.12977); `daschlab` (PyPI)
- Liu 2026, YZ Cep dimming, [arXiv:2612.10405](https://arxiv.org/abs/2612.10405)
- Schaefer 2016, [arXiv:1601.03256](https://arxiv.org/abs/1601.03256); Hippke et al. 2016, [arXiv:1601.07314](https://arxiv.org/abs/1601.07314); Lund et al. 2016, [arXiv:1605.02760](https://arxiv.org/abs/1605.02760)
- Ma et al. 2026, MFF-Net plate calibration, [arXiv:2608.01391](https://arxiv.org/abs/2608.01391)
- Tang et al. 2013, DASCH long-term variables, [arXiv:1304.7504](https://arxiv.org/abs/1304.7504)
- Donoso-Oliva et al. 2023, Astromer, [arXiv:2205.01677](https://arxiv.org/abs/2205.01677)
