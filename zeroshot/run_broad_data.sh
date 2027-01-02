#!/bin/bash
# one GPU: ROWS="broad_0.parquet broad_1.parquet ..." SETS=<train.parquet> bash zeroshot/run_broad_data.sh -> $OUTPUT_DIR/data/train.parquet (label-set data plus the second round, without near-duplicates of any test text)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
source scripts/env.sh; D=$OUTPUT_DIR/data; python zeroshot/broad_data.py rows $D/rows.parquet $ROWS
python scripts/decontam.py --train $D/rows.parquet --eval $(ls zeroshot/evals/*.json zeroshot/evals2/*.json zeroshot/evals_fresh/*.json zeroshot/evals_fresh2/*.json zeroshot/evals_fresh3/*.json | grep -v xnli) --out $D/clean.parquet --report $D/decontam.json 2>&1 | grep -v "it/s"
python zeroshot/broad_data.py merge $D/clean.parquet $SETS $D/train.parquet
