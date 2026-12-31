#!/bin/bash
# usage: MODELS=a,b OURS_DATA=<pii data dir> bash pii/run_eval_pii.sh
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh
mkdir -p $OUTPUT_DIR/logs
export HF_HOME=/tmp/hf
python pii/evaluate_pii.py --models $MODELS --ours_data "$OURS_DATA" --out $OUTPUT_DIR/pii_eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
