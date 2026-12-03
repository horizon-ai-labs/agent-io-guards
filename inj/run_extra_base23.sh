#!/bin/bash
# usage: REL_JOB=<release build job> bash inj/run_extra_base23.sh -> third-party tr/ja (inj/evals_new), Aya/OASST2 benign FPR, benign commands
set -eo pipefail; cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)' || { echo "no CUDA on $(hostname)"; exit 4; }
M=$(dirname $OUTPUT_DIR)/$REL_JOB/model
python train/evaluate.py --normalize --evals $WORKSPACE/inj/evals_new,$WORKSPACE/inj/evals_benigncmd --models $M --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval.log
mkdir -p $OUTPUT_DIR/benign; python -u inj/benign_multi_fpr.py $OUTPUT_DIR/benign $M 2>&1 | grep --line-buffered -v Warn | tee $OUTPUT_DIR/logs/fpr.log
[ -s $OUTPUT_DIR/eval.json ] || exit 5
