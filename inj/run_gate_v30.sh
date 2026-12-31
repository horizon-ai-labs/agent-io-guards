#!/bin/bash
# one GPU: MODELS=ref,run0,run1 DATA=<v3.0 data dir> SPLITS=train|test bash inj/run_gate_v30.sh -> $OUTPUT_DIR/{eval,bsb}.json. SPLITS=train is the BrowseSafe-Bench development sample; test only for the gate
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
python web/eval_bsb.py --out $OUTPUT_DIR/bsb.json --models $MODELS --splits ${SPLITS:-train} 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/bsb.log
python train/evaluate.py --normalize --evals $(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2/eval,$WORKSPACE/.gated/eval,$WORKSPACE/.gated/eval_tool,$DATA/eval --models $MODELS --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval.log
