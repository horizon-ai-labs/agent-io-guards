#!/bin/bash
# one GPU: ROWS=<rows.parquet,...> bash zeroshot/run_sets.sh -> $OUTPUT_DIR/data/train.parquet (training rows for train_group.py, near-duplicates of test texts removed)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data $OUTPUT_DIR/ev; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
source scripts/env.sh; E=zeroshot/evals,zeroshot/evals2,zeroshot/evals_fresh; python zeroshot/build_sets.py $OUTPUT_DIR/data $ROWS $E
python scripts/decontam.py --train $OUTPUT_DIR/data/all.parquet --eval $(ls zeroshot/evals/*.json zeroshot/evals2/*.json zeroshot/evals_fresh/*.json | grep -v xnli) --out $OUTPUT_DIR/data/train.parquet --report $OUTPUT_DIR/data/decontam.json 2>&1 | grep -v "it/s"
