#!/bin/bash
# GPU job: reproduce a leaderboard submission with our harness. MODELS = submitted model(s) + our control model, comma-separated.
# Standard evals (zeroshot/evals) + native-label evals (translated label sets from job feb06e40).
set -eo pipefail; cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
python zeroshot/evaluate_zs.py --models $MODELS --evals $WORKSPACE/zeroshot/evals --only "" --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
python zeroshot/evaluate_zs.py --models $MODELS --evals $(dirname $OUTPUT_DIR)/feb06e40-53c7-4eec-9c09-2bbdc295d871/native --out $OUTPUT_DIR/eval_native.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/native.log
[ -s $OUTPUT_DIR/eval_native.json ] || exit 5
