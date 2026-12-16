#!/bin/bash
# Phase 1: per-field candidate lists + series vetting + Gaia class for every field whose search is done (skips finished ones).
# Run from the scratch root. Usage: bash scripts/p1_candidates.sh <params.pkl> [top]
P=$1; TOP=${2:-8}; D=$(dirname "$0")
mkdir -p out/cand figs_p1
for mk in out/p1/*.search.done; do
  n=$(basename "$mk" .search.done)
  [ -f out/cand/${n}_vet.csv ] && continue
  mkdir -p figs_p1/$n
  python $D/candidates.py "$P" out/cand/$n figs_p1/$n --fields $n --npz out/hm/${n}_mae.npz \
    --windows out/search/p1_${n}_windows.parquet --top $TOP --veto-scale 4 > out/cand/$n.log 2>&1 || { echo "$n candidates failed"; continue; }
  python $D/series_check.py out/cand/${n}_candidates.csv data out/hm out/cand/${n}_vet.csv --top 5 > out/cand/${n}_vet.log 2>&1 \
    || echo "$n vetting failed"
done
for v in out/cand/*_vet.csv; do  # Gaia DR3 class of each vetted candidate (Be stars, Gaia variables, active dwarfs)
  [ "$v" = out/cand/p1_all_vet.csv ] && continue
  g=${v%_vet.csv}_gaia.csv; [ -f "$g" ] && continue
  # gaia_class.py writes nothing when the archive fails; stop this pass at the first failure (retried next pass)
  python $D/gaia_class.py "$v" data "$g" > /dev/null 2>&1 || { echo "$v gaia failed (archive down?)"; break; }
done
python - <<'PY'
import glob, os, pandas as pd
rows = []
for f in sorted(glob.glob("out/cand/*_vet.csv")):
    if f.endswith("p1_all_vet.csv"):
        continue
    v = pd.read_csv(f); c = pd.read_csv(f.replace("_vet.csv", "_candidates.csv"))
    v = v.merge(c[["star", "refmag", "excess", "flag", "n_good"]], on="star", how="left")
    g = f.replace("_vet.csv", "_gaia.csv")
    if os.path.exists(g):
        v = v.merge(pd.read_csv(g).reindex(columns=["star", "ra", "dec", "ruwe", "known_class"]), on="star", how="left")
    rows.append(v)
A = pd.concat(rows, ignore_index=True).sort_values("excess", ascending=False)
A.to_csv("out/cand/p1_all_vet.csv", index=False)
cols = ["star", "fname", "t0", "t1", "D", "S_clean", "excess", "refmag", "n_good", "flag", "peer_z", "nb_flux_60", "verdict", "known_class"]
cols = [c for c in cols if c in A]
print(A[cols].head(30).round(2).to_string(index=False))
PY
