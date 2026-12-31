#!/bin/bash
# usage: [MAXD=600 OURS_DATA=<data dir with eval/*.parquet, sets ours_*>] MODELS=a,b SETS=privacy_bench,tab_echr bash pii/run_eval_pii_preds.sh
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh
mkdir -p $OUTPUT_DIR/logs
export HF_HOME=/tmp/hf
python pii/evaluate_pii.py --models $MODELS --sets $SETS ${MAXD:+--max_docs $MAXD} ${OURS_DATA:+--ours_data $OURS_DATA} --save_preds --out $OUTPUT_DIR/pii_eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
