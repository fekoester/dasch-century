#!/bin/bash
# Cross-fit evaluation of the 11 training fields: calibration gate, then candidates + series vetting + Gaia class,
# each field scored by the fold model that did not train on it. Run from the scratch root after crossfit.sh.
D=$(dirname "$0")
A="field_kic846 f100p20 f285p15 f320p50 f255p40 f350p60"
B="field_yzcep f005p60 f045p45 f270p60 f020p30"
W=""; for f in $A $B; do W="$W out/search/cf_${f}_windows.parquet"; done
python $D/p1_gate.py out/search/v4_heldout_windows.parquet $W > out/cf_gate.txt 2>&1; cat out/cf_gate.txt
mkdir -p out/cand_cf figs_cf
for f in $A $B; do
  case " $A " in *" $f "*) m=B;; *) m=A;; esac
  [ -f out/cand_cf/${f}_vet.csv ] && continue
  mkdir -p figs_cf/$f
  python $D/candidates.py out/mae/cf${m}_params.pkl out/cand_cf/$f figs_cf/$f --fields $f --npz out/hm/${f}_mae.npz \
    --windows out/search/cf_${f}_windows.parquet --top 8 --veto-scale 4 > out/cand_cf/$f.log 2>&1 || { echo "$f candidates failed"; continue; }
  python $D/series_check.py out/cand_cf/${f}_candidates.csv data out/hm out/cand_cf/${f}_vet.csv --top 5 > out/cand_cf/${f}_vet.log 2>&1 || echo "$f vetting failed"
  python $D/gaia_class.py out/cand_cf/${f}_vet.csv data out/cand_cf/${f}_gaia.csv > /dev/null 2>&1 || echo "$f gaia failed"
done
