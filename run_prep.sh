#!/usr/bin/env bash
# Freeze statistics and build full-list caches with complete history.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

PREP_DIR=${PREP_DIR:-prep_full}
STATS_DIR=${STATS_DIR:-$PREP_DIR/stats}
mkdir -p logs "$PREP_DIR"

if [[ ! -f "$STATS_DIR/stats.json" ]]; then
  python src/stats.py --data data/competition --out "$STATS_DIR" --past-frac 0.20 \
    2>&1 | tee -a logs/stats.log
else
  echo "stats already in $STATS_DIR, skip"
fi

python src/prep.py \
  --data data/competition \
  --out "$PREP_DIR" \
  --stats "$STATS_DIR" \
  --splits val train \
  2>&1 | tee -a logs/prep.log
