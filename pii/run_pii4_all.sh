#!/bin/bash
# one GPU: build (or DATA=<dir>) + train + dev sets. JOBS="job dirs" V0_N=150000 BASE=jhu-clsp/mmBERT-small EXTRA="--epochs 2" [CMP=,other_model] bash pii/run_pii4_all.sh
set -eo pipefail
[ -z "$DATA" ] && { bash pii/run_pii4_build.sh; DATA=$OUTPUT_DIR/data; }
export DATA BASE EXTRA; bash pii/run_train_tok.sh
[ -d $DATA/dev ] && export OURS_DATA=$DATA/dev MAXD=3000
MODELS=$OUTPUT_DIR/model$CMP SETS=redactionbench,privacy_bench,tab_echr,ru_pii_benchmark,ours_short bash pii/run_eval_pii_preds.sh
