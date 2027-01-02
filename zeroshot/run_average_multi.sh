#!/bin/bash
# one GPU: MODELS="dir dir ..." bash zeroshot/run_average_multi.sh -> $OUTPUT_DIR/model = average of several-label runs, multi.json and dev_template.json as run_multi.sh (development sets only, never evals_multi_fresh)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh; python zeroshot/average.py $OUTPUT_DIR/model $MODELS
python zeroshot/evaluate_multi.py --models $OUTPUT_DIR/model --evals zeroshot/evals_multi --out $OUTPUT_DIR/multi.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
N=$(dirname $OUTPUT_DIR)/feb06e40-53c7-4eec-9c09-2bbdc295d871/native
python zeroshot/evaluate_single.py --models $OUTPUT_DIR/model --evals zeroshot/evals,zeroshot/evals2,zeroshot/evals_fresh,$N --out $OUTPUT_DIR/dev_template.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
