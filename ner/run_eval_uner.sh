#!/bin/bash
# usage: MODELS=a,b SPLITS="dev test" bash ner/run_eval_uner.sh -> $OUTPUT_DIR/uner_{dev,test}.json
set -o pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
source scripts/gpu_ok.sh
for s in $SPLITS; do
PYTHONDONTWRITEBYTECODE=1 python ner/eval_ner.py --models $MODELS --evals ner/uner/$s --out $OUTPUT_DIR/uner_$s.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log
done
