#!/bin/bash
# one GPU: open guards on the twin benchmark (.gated/twins/eval_v1). MODELS=<a,b,..> [PIGUARD=1] bash inj/run_eval_twins.sh -> $OUTPUT_DIR/eval_results.json
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
run() { python train/evaluate.py --evals .gated/twins/eval_v1 --out $OUTPUT_DIR/eval_results.json "$@" 2>&1 | grep --line-buffered -v "it/s\]" | tee -a $OUTPUT_DIR/logs/eval.log; }
run --models $MODELS
# PIGuard ships its own model class; its code was read at this commit (see train/run_eval_windows2.sh)
[ -z "$PIGUARD" ] || run --models leolee99/PIGuard --trust_remote_code --revision dd78b24e330193a22d2293ac66922dd4f982f563
