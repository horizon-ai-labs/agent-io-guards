#!/bin/bash
# one GPU, one-choice line, second attempt: MODELS="dir dir dir" bash zeroshot/run_average2.sh -> as run_average.sh, plus fresh2.json: the average on evals_fresh2 (development data since the second attempt; never evals_fresh3)
set -eo pipefail; bash zeroshot/run_average.sh; export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh
python zeroshot/evaluate_single.py --models $OUTPUT_DIR/model --evals zeroshot/evals_fresh2 --out $OUTPUT_DIR/fresh2.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
