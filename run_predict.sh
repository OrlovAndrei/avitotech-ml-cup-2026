#!/usr/bin/env bash
# Build the test cache if needed and write runs/.../submission.parquet.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

RUN_DIR=${RUN_DIR:-runs/history_cross}
PREP_DIR=${PREP_DIR:-prep_full}
STATS_DIR=${STATS_DIR:-$PREP_DIR/stats}
[[ -f "$RUN_DIR/model.pt" ]] || { echo "error: $RUN_DIR/model.pt not found"; exit 1; }
mkdir -p logs "$RUN_DIR"

if [[ ! -f "$PREP_DIR/test/meta.json" ]]; then
  [[ -f "$STATS_DIR/stats.json" ]] || { echo "error: run run_prep.sh first"; exit 1; }
  python src/prep.py \
    --data data/competition \
    --out "$PREP_DIR" \
    --stats "$STATS_DIR" \
    --splits test \
    2>&1 | tee -a logs/prep_test.log
fi

python src/predict.py \
  --data data/competition \
  --prep "$PREP_DIR" \
  --run "$RUN_DIR" \
  --out "$RUN_DIR/submission.parquet" \
  --batch-size "${EVAL_BATCH_SIZE:-16}" \
  --check-template data/competition/sample_submission.parquet \
  2>&1 | tee -a "$RUN_DIR/predict.log"
