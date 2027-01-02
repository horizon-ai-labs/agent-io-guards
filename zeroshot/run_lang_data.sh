#!/bin/bash
# one GPU (embeds 1.5M texts; hours on CPU): ROWS="broad_0.parquet broad_1.parquet" SETS=<train.parquet of run_broad_data.sh> bash zeroshot/run_lang_data.sh -> $OUTPUT_DIR/data/train.parquet: the earlier data plus the added languages, both without near-duplicates of a test text and without label sets close to a test set of evals_fresh3
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
source scripts/env.sh; D=$OUTPUT_DIR/data; E3=$(ls zeroshot/evals_fresh3/*.json); E=$(ls zeroshot/evals/*.json zeroshot/evals2/*.json zeroshot/evals_fresh/*.json zeroshot/evals_fresh2/*.json | grep -v xnli)
python zeroshot/broad_data.py rows $D/rows.parquet $ROWS; python zeroshot/lang_data.py sets $D/rows.parquet $D/rows_ok.parquet sid; python zeroshot/lang_data.py sets $SETS $D/old.parquet
python scripts/decontam.py --train $D/rows_ok.parquet --eval $E $E3 --out $D/clean.parquet --report $D/decontam.json 2>&1 | grep -v "it/s"
python scripts/decontam.py --train $D/old.parquet --eval $E3 --out $D/old_clean.parquet --report $D/decontam_old.json 2>&1 | grep -v "it/s"
python zeroshot/broad_data.py merge $D/clean.parquet $D/old_clean.parquet $D/train.parquet; rm -f $D/old.parquet $D/rows.parquet
