#!/bin/bash
# one GPU: BASE=<single-pass model> SETS=<one-choice train.parquet> TAGS=<several-label train.parquet of run_multi_data.sh> [EXTRA="--lr 2e-5 --epochs .33"] bash zeroshot/run_multi.sh -> $OUTPUT_DIR/model, multi.json (several labels) and dev_template.json (one choice); development sets only, never evals_fresh2 or evals_multi_fresh
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh; clean() { grep --line-buffered -vE "it/s\]|Warning"; }
python zeroshot/train_single.py --base $BASE --sets $SETS --tags $TAGS --pair_w 0 --out $OUTPUT_DIR/model $EXTRA 2>&1 | clean
N=$(dirname $OUTPUT_DIR)/feb06e40-53c7-4eec-9c09-2bbdc295d871/native
python zeroshot/evaluate_multi.py --models $OUTPUT_DIR/model --evals zeroshot/evals_multi --out $OUTPUT_DIR/multi.json 2>&1 | clean
python zeroshot/evaluate_single.py --models $OUTPUT_DIR/model --evals zeroshot/evals,zeroshot/evals2,zeroshot/evals_fresh,$N --out $OUTPUT_DIR/dev_template.json 2>&1 | clean
