#!/bin/bash
# one GPU: MODELS=a,b [LENS="512 2048 8192"] [BS=16] bash rerank/run_eval_long.sh -> $OUTPUT_DIR/long_<max_len>.json (MLDR dev, 60 queries x 8 long documents in 13 languages)
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf
for L in ${LENS:-512 2048 8192}; do echo "== max_len $L"
  python rerank/eval_rerank.py --models $MODELS --evals ${EVALS:-rerank/evals_long} --out $OUTPUT_DIR/long_$L.json --bs ${BS:-16} --max_len $L 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log
done
