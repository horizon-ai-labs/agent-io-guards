#!/bin/bash
# one GPU: MODELS=a,b bash rerank/run_chunk_compare.sh -> $OUTPUT_DIR/chunks.json (whole documents against the best chunk, MLDR development split)
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf
python rerank/chunk_compare.py --models $MODELS --evals rerank/evals_long --out $OUTPUT_DIR/chunks.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/chunks.log
