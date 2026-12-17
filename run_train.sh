#!/usr/bin/env bash
# Train history-cross with ListNet; save the best full val NDCG checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

RUN_DIR=${RUN_DIR:-runs/history_cross}
PREP_DIR=${PREP_DIR:-prep_full}
mkdir -p "$RUN_DIR" logs
EMB_ARGS=()
if [[ ${EMB_IN_RAM:-0} == 1 ]]; then
  EMB_ARGS+=(--emb-in-ram)
fi

python src/train.py \
  --data data/competition \
  --prep "$PREP_DIR" \
  --out "$RUN_DIR" \
  --epochs "${EPOCHS:-20}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --eval-batch "${EVAL_BATCH_SIZE:-16}" \
  --seed "${SEED:-42}" \
  --lr "${LR:-3e-4}" \
  --tau "${TAU:-0.7}" \
  --patience "${PATIENCE:-6}" \
  "${EMB_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN_DIR/train.log"

python src/plot.py --run "$RUN_DIR"
