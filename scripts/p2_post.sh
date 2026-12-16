#!/bin/bash
# Phase-2 post-processing lane, run beside the archive_run.py drivers (from the scratch root):
# every few minutes, candidates + series vetting + Gaia class for each searched field (p1_candidates.sh), then
# free the disk of finished fields: the raw light-curve JSON (except the candidates' own files, which the
# vetting and pixel checks read) and the MAE arrays (rebuildable with `mae build`). Kept per field: the
# parquet table, the hierarchical-fit params, the windows parquet and the candidate tables (~57 MB).
# Stops when no driver is running and three passes in a row clean nothing new.
# Usage: bash scripts/p2_post.sh <params.pkl> [prefix=p2]
P=$1; PRE=${2:-p2}; D=$(dirname "$0")
clean() {
  for v in out/cand/${PRE}_*_vet.csv; do
    [ -f "$v" ] || continue
    n=$(basename "$v" _vet.csv)
    # vetted is enough: the Gaia step reads only the candidates' own files, which are kept, so it can catch up
    # later (it is retried every pass while the archive is down)
    [ -f out/p1/$n.clean.done ] && continue
    python - "$n" <<'PY'
import glob, os, sys
import pandas as pd
n = sys.argv[1]
c = f"out/cand/{n}_candidates.csv"
keep = set(pd.read_csv(c).star.str.split(":", n=1).str[1]) if os.path.exists(c) else set()
freed = 0
for f in glob.glob(f"data/{n}/lc_*.json.gz"):
    if os.path.basename(f)[3:-8] not in keep:
        freed += os.path.getsize(f); os.remove(f)
m = f"out/hm/{n}_mae.npz"
if os.path.exists(m):
    freed += os.path.getsize(m); os.remove(m)
open(f"out/p1/{n}.clean.done", "w").write(f"{freed / 1e6:.0f} MB freed\n")
PY
  done
}
while true; do
  bash $D/p1_candidates.sh "$P" > out/cand/${PRE}_post_last.txt 2>&1
  clean
  echo "$(TZ=Asia/Tokyo date +%H:%M) searched $(ls out/p1/${PRE}_*.search.done 2>/dev/null | wc -l)" \
       "vetted $(ls out/cand/${PRE}_*_vet.csv 2>/dev/null | wc -l) gaia $(ls out/cand/${PRE}_*_gaia.csv 2>/dev/null | wc -l) cleaned $(ls out/p1/${PRE}_*.clean.done 2>/dev/null | wc -l)" \
       "disk $(df -h . | awk 'NR==2{print $4}') free"
  # stop once the drivers are gone, three passes in a row cleaned nothing new and every vetted field has its
  # Gaia classes (failed fields are retried until then and listed by the last pass); give up on Gaia after ~2 h
  nc=$(ls out/p1/${PRE}_*.clean.done 2>/dev/null | wc -l)
  ng=$(( $(ls out/cand/${PRE}_*_vet.csv 2>/dev/null | wc -l) - $(ls out/cand/${PRE}_*_gaia.csv 2>/dev/null | wc -l) ))
  if ! pgrep -f "archive_run.py" > /dev/null; then
    [ "$nc" = "$last" ] && idle=$((idle + 1)) || idle=0
    [ "${idle:-0}" -ge 3 ] && [ "$ng" -le 0 ] && { echo "done"; break; }
    [ "${idle:-0}" -ge 40 ] && { echo "done ($ng fields without Gaia classes)"; break; }
  fi
  last=$nc
  sleep 180
done
