#!/bin/bash
# CPU job: BASE=<v2 train.parquet> ROWS=tr_0.parquet,... bash zeroshot/run_filter_rows.sh -> $OUTPUT_DIR/train.parquet, train.json
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -e
source scripts/env.sh; python -m pip install -q --no-deps --target ${TMPDIR:-/tmp}/ft fasttext-predict; export PYTHONPATH=${TMPDIR:-/tmp}/ft HF_HUB_DISABLE_PROGRESS_BARS=1
python zeroshot/filter_rows.py $OUTPUT_DIR/train.parquet $BASE $ROWS
