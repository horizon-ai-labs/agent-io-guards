#!/bin/bash
# usage: IN=... MODEL=... [CONC=600 BATCH=8 BUDGET=200 MAX=...] bash ner/run_or_label.sh  (CPU job) -> $OUTPUT_DIR/<model>.jsonl
mkdir -p $OUTPUT_DIR/logs; set -a; source .secrets/openrouter.env; set +a; ulimit -n 8192
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OUT_DIR=$OUTPUT_DIR
python3 ner/or_label.py 2>&1 | tee $OUTPUT_DIR/logs/label.log
