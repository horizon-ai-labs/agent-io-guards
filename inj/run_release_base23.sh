#!/bin/bash
# usage: SRC_JOB=<training job id> bash inj/run_release_base23.sh -> $OUTPUT_DIR/model (release dir: weights, tokenizer w/ normalizer, ONNX
# fp32 + int8), as-shipped eval on all injection evals (+ eval_tool), the ANSI-rule check of the built tokenizer, and the ONE-TIME score of
# the release dir on the independent claim set (.gated/claim_eval: sealed + public headline items).
set -eo pipefail
cd $WORKSPACE; R=$(dirname $OUTPUT_DIR); V2=$R/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2
SRC=$R/$SRC_JOB/model BASE=jhu-clsp/mmBERT-base EV=$V2/eval bash release/run_release_build.sh
source scripts/env.sh
python -c "
import json; t=json.load(open('$OUTPUT_DIR/model/tokenizer.json')); s=json.dumps(t['normalizer'])
assert '\\\\u001b' in s or '\\x1b' in s, 'ANSI rule missing'; print('[check] ANSI rule present in release tokenizer')"
python train/evaluate.py --normalize --evals $V2/eval,$WORKSPACE/.gated/eval,$WORKSPACE/.gated/eval_tool --models $OUTPUT_DIR/model --out $OUTPUT_DIR/eval_results.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval.log
python train/evaluate.py --normalize --evals $WORKSPACE/.gated/claim_eval --models $OUTPUT_DIR/model --out $OUTPUT_DIR/claim_results.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/claim.log
[ -s $OUTPUT_DIR/claim_results.json ] || exit 5
