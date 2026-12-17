# Plan: cross-fitted archive search

Status (2026-12-16 09:00 JST): **phase 1 done.** It builds on the v3/v4 MAE nulls, the memorisation test
and the upgraded vetting (`series_check.py` with peers and blend risk, plus the `cutout_phot.py --window`
pixel check).
- 50 new fields (9451 stars) were searched with v4_all. Calibration holds; see `docs/notes.md` "Phase 1
  search complete".
- Injection completeness was measured on 12 fields with box shapes only; the asym, ramp and periodic shapes
  are not done. From it, a 95% occurrence limit of f < 5e-4 for ≥ 0.35 mag, ≥ 2 yr dimmings.
- The 11 training fields were cross-fitted: YZ Cep is recovered blind, and the vetting rule that rejected it
  is fixed.
- Survivors: Be stars only (Gaia ESP-ELS). 157265429 is now identified as a Gaia-variable K dwarf (activity).
- **Phase 2a done (2026-12-17 15:55 JST):** 204 more fields (37,346 stars in the tables, 35,321 searched), 12
  cells x 17 fields, no failed stage. Calibration holds away from the plane and is loose in crowded bulge
  fields (per-field q99 absorbs it). No unexplained candidate deeper than 0.35 mag; 16 shallow (0.07-0.23 mag)
  multi-series survivors. The Damon patrol cameras are now one instrument family in the vetting. Injection
  completeness on 24 phase-2 fields done (19:40 JST); star-weighted limits in `results/limits.txt`, e.g.
  f < 1.0e-4 (2-20 yr, 0.6-1 mag) and f < 1.2e-4 (2-20 yr, 0.35-0.6 mag) from detection
  completeness. Including vetting losses (`scripts/inject_vet.py`): f < 2.4e-4 and 2.1e-4. Vetting keeps only
  19-55% of the detected injections. See `docs/notes.md` "Vetting completeness".
- **Release prep (17 Dec):** README, LICENSE (MIT), CITATION.cff (author TODO), frozen null in `models/`,
  AASTeX draft in `paper/` (`scripts/paper_figures.py` makes the figures; `rate_limit.py` writes the tables).
- Not done: figures per survivor (beyond f111m18), Notion update, span-window preference in vetting,
  per-(star, series) offsets for the patrol cameras.

## 1. Principle: no field is scored by a model that trained on it

The leave-one-field-out test showed what happens otherwise (`docs/notes.md`, "Memorisation test").
- A field in the training set has tail scores 10–20% too low.
- Its threshold is also too low.
- Its injections look about 5 points more complete than they are.

The rule is therefore:

| fields | scored by |
|---|---|
| new archive fields | v4 trained on all 13 current fields (`v4_all`, see step 2): never seen, so clean |
| f330p30, f110p35 (indices 6, 7) | the existing v4 (held out since the start) |
| the other 11 training fields | 2-fold cross-fit: models `cf_A` and `cf_B`, each trained on one half plus 6/7 held out for validation, each scoring the other half |

The folds are split by field and balanced in star count and in Galactic latitude.
- Fold A: kic846, f100p20, f285p15, f320p50, f255p40, f350p60.
- Fold B: yzcep, f005p60, f045p45, f270p60, f020p30.

## 2. Models to train (about 1 h each on 4 idle cores; the 12k-step v3 recipe plus the 4k-step v4 g head)

1. `cf_A`: trained on fold A, scores fold B.
2. `cf_B`: trained on fold B, scores fold A.
3. `v4_all`: trained on all 13 fields, with a 15% random star split for validation. It scores the new fields.

Checks before use, with step 4 as the gate:
- Held-out span calibration (2S vs χ²₁ tail fractions).
- The YZ Cep score.
- Injection completeness on f330p30/f110p35 must match v4 within noise.

## 3. New fields (phase 1: 50 fields, about 20k stars)

- Cones of 45′ (2700″), APASS B < 14, as before. This is about 400 stars a field, ranging from about 120 at
  high latitude to 500 in the plane.
- Stratified sampling:
  - 4 bins in |b| (0–5°, 5–15°, 15–40°, > 40°);
  - 3 bins in Dec (+60° and up, 0 to +60°, south);
  - fields placed on the DASCH plate-density map (`queryexps` counts). Fields with fewer than about 1500 plates
    are skipped.
- Per field: `run_field.sh` (pull, prep, hierarchical fit, noise kernel; the joint fit is optional), then
  `mae build`, then `mae_search search --noleak --ends` with v4_all.

Cost, measured on the current fields:

| step | time |
|---|---|
| pull | about 2 min a field |
| hierarchical fit + MAE arrays | about 8 min |
| search | about 1 s a star, so about 7 min |
| **total** | about **20 min a field**, i.e. about 17 h for 50 fields, sequentially |

Disk: about 0.45 MB a star of raw JSON, so about 9 GB. The raw JSON is deleted after `prep`, except for
candidates.

Gate after the first 5 new fields:
- the held-out NLL gain and the span 2S tail fractions on new fields must match fields 6/7;
- otherwise the null does not transfer, and the training set has to be extended first.

## 4. Thresholds and candidate list

- Per field: the q99 and q99.9 of the star span-S_max, using real stars only.
- End windows (head/tail) only at ≤ 60% of rows hidden, with the v4 g_W correction.
- Ranking statistic: S_max / q99(field). Candidates are those above 1.5 × q99, or in the top 5 of a field.
- Second opinion: v2 noleak, with the same rule. The union of the two lists is kept, tagged by model.
- Automatic flags as before: vanish, nodet, few, bright, late, plus the field-coherence veto.

## 5. Vetting cascade (cheapest first)

1. `series_check.py`, which now includes:
   - per-series shifts and homogeneity;
   - detection fraction;
   - k = 8 nearest-neighbour differential;
   - two-level blend test;
   - **magnitude-peer control** (`peer_z`, `peer_frac`);
   - **blend risk** (`nb_flux_60`, `nb_flux_120`, and the trend of the shift with image size).

   Verdicts are "multi-series consistent" or "...; blend risk: pixel check". Survivors go to step 2.
2. **Pixel check**: `cutout_phot.py --window t0 t1` on the sharp series (rh, rl, i, ir, md, mc and similar),
   with comparison stars bracketing the target.
   - Pass: own Δm agrees with DASCH Δm within 2σ, own Δm is above 4σ, and the comparison stars have
     sd < 0.05.
   - About 15 min per star, run 4 at a time.
3. Stacked difference image (`cutout_stack.py`) of the best series, for the write-up.
4. Catalogue cross-match. This needs a working route to Gaia/SIMBAD/VSX, which is currently blocked (§7).

Expected yield, from the 13-field run: of 3262 stars, 40 were vetted and 1 survived the pixel check. That
suggests about 5–10 survivors in phase 1.

## 6. Deliverables

- `results/archive_p1_candidates.csv` and `results/archive_p1_vetting.csv`.
- A figure per survivor: light curve by series, pixel-check light curve and stack.
- Completeness: injections in 10 of the new fields (box, asym, ramp and periodic shapes; 100 each).
- An updated `docs/notes.md` section, and the Notion page.

## 7. Open dependencies

- **CDS (VizieR, SIMBAD) connections are reset by the egress proxy**, even though the hosts are allowlisted.
  Alternatives that would need allowlisting:
  - gea.esac.esa.int (Gaia TAP);
  - irsa.ipac.caltech.edu (2MASS, WISE, ZTF);
  - mast.stsci.edu (TESS);
  - the CfA VizieR mirror, vizier.cfa.harvard.edu.
- Container lifetime: the 17 h run has to be resumable. `pull` already skips stars it has; a per-field done
  marker is needed in the driver script.
