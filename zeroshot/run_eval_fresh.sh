#!/bin/bash
# one GPU: MODELS=<a,b,...> EVALS=zeroshot/evals_fresh bash zeroshot/run_eval_fresh.sh -> $OUTPUT_DIR/fresh.json (comparison models for the card)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh
python zeroshot/evaluate_zs.py --models $MODELS --evals $EVALS --out $OUTPUT_DIR/fresh.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
