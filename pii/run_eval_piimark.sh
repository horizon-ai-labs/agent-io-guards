#!/bin/bash
# one GPU: MODELS=a,b bash pii/run_eval_piimark.sh -> $OUTPUT_DIR/piimark.json
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
python pii/eval_piimark.py --models $MODELS --out $OUTPUT_DIR/piimark.json ${LIMIT:+--limit $LIMIT} 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/piimark.log
