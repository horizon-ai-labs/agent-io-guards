#!/bin/bash
# usage: BASE=jhu-clsp/mmBERT-small DATA=<dir> EXTRA="..." [EVAL_ONLY=] bash zeroshot/run_train.sh
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python train/train.py --base $BASE --data $DATA --out $OUTPUT_DIR/model --labels not_entailment,entailment --max_len 1024 $EXTRA 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/train.log
python zeroshot/evaluate_zs.py --models $OUTPUT_DIR/model --evals $WORKSPACE/zeroshot/evals --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
