#!/bin/bash
# GPU job: MODEL=<dir> WINDOW=1024 bash web/run_explain.sh -> $OUTPUT_DIR/explain.jsonl
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
source scripts/gpu_ok.sh
python web/explain_bsb.py $MODEL ${WINDOW:-1024} $OUTPUT_DIR/explain.jsonl 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/explain.log
