# Cross-fit nulls for the 11 training fields (docs/archive_search_plan.md §1-2). Runs after the injection lanes.
cd "${WORK:?set WORK to the work directory with data/ and out/}" && source venv/bin/activate
while pgrep -f "p1_inject.py run" >/dev/null; do sleep 60; done
A="field_kic846 f100p20 f285p15 f320p50 f255p40 f350p60"
B="field_yzcep f005p60 f045p45 f270p60 f020p30"
V="f330p30 f110p35"
for fold in A B; do
  eval F=\$$fold; P=""; for f in $F $V; do P="$P out/hm/${f}_mae.npz"; done
  nf=$(echo $F | wc -w); VF="$nf,$((nf+1))"
  if [ ! -f out/mae/cf${fold}_params.pkl ]; then
    python -m dasch_century.mae train out/mae/cf${fold}3 $P --steps 12000 --eval-every 1000 --noleak --tail-frac 0.25 --jitter 0.3,0.3 --val-fields $VF > out/mae/cf${fold}3_run.log 2>&1 || { echo "cf$fold v3 failed"; exit 1; }
    python -m dasch_century.mae train out/mae/cf${fold} $P --steps 4000 --eval-every 500 --noleak --tail-frac 0.25 --jitter 0.3,0.3 --shared --init out/mae/cf${fold}3_params.pkl --lr 3e-4 --val-fields $VF > out/mae/cf${fold}_run.log 2>&1 || { echo "cf$fold v4 failed"; exit 1; }
  fi
  echo "$(TZ=Asia/Tokyo date +%H:%M) cf$fold trained"
done
# each fold's model scores the other fold (two searches side by side)
search() { m=$1; shift; for f in "$@"; do [ -f out/search/cf_${f}_windows.parquet ] || python -m dasch_century.mae_search search out/mae/cf${m}_params.pkl out/search/cf_${f} out/hm/${f}_mae.npz --noleak --ends > out/search/cf_${f}.log 2>&1; echo "$(TZ=Asia/Tokyo date +%H:%M) cf search $f rc=$?"; done; }
search B $A & search A $B & wait
