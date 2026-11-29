#!/bin/bash
# usage: JOBS="<release build ids>" AUDIT_JOB=<contam_audit_all job> bash prompt/run_eval_clean.sh -> $OUTPUT_DIR/clean.json
set -eo pipefail; cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
R=$(dirname $OUTPUT_DIR); M=""; for j in $JOBS; do M="$M $R/$j/model"; done
python prompt/eval_clean.py $OUTPUT_DIR/clean.json $R/$AUDIT_JOB/items_multilingual-prompt-task-complexity-small.parquet $M 2>&1 | grep -v Warn | tee $OUTPUT_DIR/logs/eval.log
[ -s $OUTPUT_DIR/clean.json ] || exit 5
