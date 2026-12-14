#!/usr/bin/env bash
# Pull -> prep -> hierarchical fit -> event scan -> drift kernel -> joint event fit for one cone.
# Usage: scripts/run_field.sh RA_DEG DEC_DEG RADIUS_ARCSEC MAGLIM OUTDIR
set -euo pipefail
RA=$1; DEC=$2; RAD=$3; MAGLIM=$4; OUT=$5
NAME=$(basename "$OUT")
mkdir -p "$OUT" out
python -m dasch_century.pull "$RA" "$DEC" "$RAD" "$MAGLIM" "$OUT"
python -m dasch_century.prep "$OUT" "$OUT.parquet"
python -m dasch_century.hiermodel "$OUT.parquet" "out/$NAME"
python -m dasch_century.events "$OUT.parquet" "out/$NAME"
python -m dasch_century.noise "$OUT.parquet" "out/$NAME"
python -m dasch_century.joint "$OUT.parquet" "out/$NAME" 100 0
