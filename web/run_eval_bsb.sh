#!/bin/bash
# GPU job: MODELS=a,b SPLITS=train bash web/run_eval_bsb.sh -> $OUTPUT_DIR/bsb.json
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
source scripts/gpu_ok.sh
python web/eval_bsb.py --out $OUTPUT_DIR/bsb.json --models $MODELS --splits ${SPLITS:-train} 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/bsb.log
