# dasch-century

**How often do stars change by tenths of a magnitude over decades?** A search of 44,772 stars in the Harvard
**DASCH** photographic-plate archive (1885–1990), using a likelihood-native, self-supervised null model of
plate light curves.

## Result in one paragraph

We searched 254 randomly placed fields (0.75° cones, APASS B < 14, all Galactic latitudes) for multi-year
dimmings and brightenings, then vetted every candidate above its field's 99% threshold: plate-series and
instrument-family consistency, blend and misidentification tests, local zero-points, field peers, and Gaia DR3
classes. **No unexplained event deeper than 0.35 mag survives.** The 17 survivors without a known variability
class are all shallow (0.07–0.23 mag). Injection–recovery through the whole pipeline, vetting included, on 36 of the fields gives 95% upper limits on the
fraction of stars with such an event in the century. For 2–20 yr dimmings they are **f < 2.1×10⁻⁴ (0.35–0.6 mag)
and f < 2.4×10⁻⁴ (0.6–1 mag)**; all bins are in [`results/limits.txt`](results/limits.txt). Detection is not the bottleneck: the
vetting keeps only 19–55% of the injected events that the search detects, and lossless vetting would tighten
the limits by factors of 2–6. The positive control, YZ Cep
(1.1 mag, 1924–41), is recovered blind as rank 1 of its field.

Paper draft: [`paper/main.pdf`](paper/main.pdf) (build the arXiv package with `paper/make_arxiv.sh`). Running log of every decision and dead end: [`docs/notes.md`](docs/notes.md).

## Method

1. **Hierarchical plate model** (`src/dasch_century/hiermodel.py`). For star *i* on plate *p*:
   - the mean is μ = a_i + b_i τ_p + δ_{i,s} + z_p + k_p r_i + c_p χ_i, with plate zero-point, magnitude and
     colour terms, star × series offsets, and a secular slope;
   - the likelihood is censored and categorical. Each row is one of: a good detection (Student-t), a near-limit
     detection (interval-censored), a false match, a dropout, or a non-detection below the plate limit.
     In DASCH most of the information about a fading star sits in its non-detections.
2. **Masked autoencoder as a learned null** (`mae.py`, `docs/mae.md`). A small transformer (d = 64, 4 layers)
   over 210 half-year bins predicts a star's deviation from the plate model in masked spans of 0.5–20 yr.
   - Its loss is the exact censored likelihood of the masked plates (Gauss–Hermite over a shared bin offset).
   - Training uses level/slope jitter, so the star's own fitted parameters cannot leak the event into the
     baseline.
   - A learned shared-offset variance g_W calibrates long windows.
3. **Window test** (`mae_search.py`). S_W = max_D ℓ_W(D) − ℓ_W(0) for every window of 0.5–20 yr, plus head and
   tail windows. On held-out fields 2S follows χ²₁ (tail fractions 0.043 / 0.012 / 0.003 at the
   5 / 1 / 0.1% points).
4. **Candidates and vetting** (`scripts/candidates.py`, `series_check.py`, `gaia_class.py`, `cutout_phot.py`).
   Candidates are the stars above their field's 99% threshold. They are tested for independent-telescope
   consistency and against the artefacts we found in the archive: patrol-camera misidentifications, PSF-dependent
   blends, the Damon patrol cameras, and field-wide plate systematics. Survivors are cross-matched with Gaia DR3
   variability classes and, where needed, re-measured on the plate pixels.
5. **Completeness and limits** (`scripts/p1_inject.py`, `inject_vet.py`, `rate_limit.py`). Box dimmings are
   injected into real light curves, re-fitted and re-searched exactly as in the search, then vetted. The limits
   use completeness per |b| band, weighted by the number of stars searched in each band.

## Layout

| path | contents |
|---|---|
| `src/dasch_century/` | data pull and prep, hierarchical model, event scan, joint fit, MAE, learned-null search |
| `scripts/` | archive drivers, candidates, vetting, injections, limits, figures (each has a usage docstring) |
| `models/v4all_params.pkl` | the frozen learned null used for the archive search (trained on the 13 development fields) |
| `results/p1/`, `results/p2/` | per-field vetting tables, candidate lists, calibration gates, injections |
| `results/limits.{txt,csv}` | occurrence-rate limits |
| `results/cf/` | development fields, each scored by a cross-fitted model that never saw it |
| `docs/notes.md` | lab notebook (all numbers in the paper trace back to it) |
| `docs/archive_search_plan.md` | the archive-search plan and status |
| `paper/` | AASTeX manuscript |

## Reproducing

Needs Python ≥ 3.10 and about 4 CPU cores. Raw light curves are pulled from the public DASCH DR7 API (no key)
into a work directory, which is not in this repository (about 0.35 MB of gzipped JSON per star, so about 15 GB for
the 254 fields; the post-processing lane deletes it once a field is vetted).

```bash
pip install -e .
cd $WORK   # holds data/, out/ (both git-ignored)
python /path/to/dasch-century/scripts/archive_fields.py existing_fields.csv out/p2_fields.csv --prefix p2 --per-cell 17 --seed 2
python /path/to/dasch-century/scripts/archive_run.py out/p2_fields.csv /path/to/dasch-century/models/v4all_params.pkl
bash /path/to/dasch-century/scripts/p2_post.sh                     # candidates, vetting, Gaia class, cleanup
python /path/to/dasch-century/scripts/p1_inject.py select p2 2      # injection fields
python /path/to/dasch-century/scripts/p1_inject.py run /path/to/dasch-century/models/v4all_params.pkl p2
python /path/to/dasch-century/scripts/p1_inject.py score out/p2_inj p2
PYTHONPATH=/path/to/dasch-century/scripts python /path/to/dasch-century/scripts/inject_vet.py p2 <fields>
python /path/to/dasch-century/scripts/rate_limit.py out results/limits.txt
```

Model training (`python -m dasch_century.mae train …`) and the cross-fit are in `scripts/crossfit.sh`.

## Acknowledgements and data

This work uses data from the DASCH project at Harvard University. Per the DASCH data policy, publications using
DASCH data acknowledge the project and its funding (NSF grants AST-0407380, AST-0909073 and AST-1313370).
It also uses Gaia DR3 (ESA, processed by DPAC) and APASS. This repository contains only derived tables; the
plate data are served by DASCH (https://dasch.cfa.harvard.edu).

## Citation

See [`CITATION.cff`](CITATION.cff). Archived releases have a Zenodo DOI.

## License

Code: MIT ([`LICENSE`](LICENSE)). Derived tables: CC BY 4.0.
