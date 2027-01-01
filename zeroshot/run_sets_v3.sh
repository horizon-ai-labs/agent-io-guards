#!/bin/bash
# one GPU: ROWS=<train.parquet of run_filter_rows.sh> bash zeroshot/run_sets_v3.sh -> $OUTPUT_DIR/data/train.parquet: the same removal of label sets and texts as run_sets.sh, now against the v3 test sets (the filters of build_sets.py change nothing on rows that passed them before)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
source scripts/env.sh; python zeroshot/build_sets.py $OUTPUT_DIR/data $ROWS zeroshot/evals_fresh2
python scripts/decontam.py --train $OUTPUT_DIR/data/all.parquet --eval zeroshot/evals_fresh2/*.json --out $OUTPUT_DIR/data/train.parquet --report $OUTPUT_DIR/data/decontam.json 2>&1 | grep -v "it/s"
