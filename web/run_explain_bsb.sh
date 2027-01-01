#!/bin/bash
# GPU job: MODELS="dir1 dir2" W=1024 N=60 bash web/run_explain_bsb.sh -> $OUTPUT_DIR/explain_<k>.jsonl (development split of BrowseSafe-Bench only)
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
source scripts/gpu_ok.sh; k=0
for m in $MODELS; do python web/explain_bsb.py $m ${W:-1024} $OUTPUT_DIR/explain_$k.jsonl ${N:-60} 2>&1 | grep --line-buffered -v "it/s\]" | tee -a $OUTPUT_DIR/logs/explain.log; k=$((k + 1)); done
