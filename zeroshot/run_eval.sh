#!/bin/bash
# usage: MODELS=a,b [EVALS=dir] [ONLY=names] bash zeroshot/run_eval.sh
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python zeroshot/evaluate_zs.py --models $MODELS --evals ${EVALS:-$WORKSPACE/zeroshot/evals} --only "${ONLY:-}" \
  --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
