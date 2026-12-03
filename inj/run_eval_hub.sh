#!/bin/bash
# GPU job: evaluate Hub models (MODELS, comma-separated, as shipped) on the same sets as train/run_train_distill.sh (+ eval_tool).
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
V2=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2
python train/evaluate.py --normalize --evals $V2/eval,$WORKSPACE/.gated/eval,$WORKSPACE/.gated/eval_tool --models $MODELS --out $OUTPUT_DIR/eval_results.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval.log
[ -s $OUTPUT_DIR/eval_results.json ] || exit 5
