#!/bin/bash
# GPU job: DATA=<build job> MODELS=a,b bash web/run_eval_others.sh -> $OUTPUT_DIR/others.json
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
source scripts/gpu_ok.sh
python web/eval_others.py --data $(ls -d $(dirname $OUTPUT_DIR)/$DATA*/data) --out $OUTPUT_DIR/others.json --models $MODELS 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/others.log
