#!/bin/bash
# usage: DATA=... BASE=... EXTRA="..." bash pii/run_train_tok.sh
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh
mkdir -p $OUTPUT_DIR/logs
python pii/train_tok.py --base $BASE --data $DATA --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/train.log
