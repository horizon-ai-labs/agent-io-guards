#!/bin/bash
# usage: bash inj/run_contam_audit.sh -> $OUTPUT_DIR/{summary.csv,items.parquet}  (inj/contam_audit.py; GPU for embeddings)
set -eo pipefail; cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
R=$(dirname $OUTPUT_DIR); G=$WORKSPACE/.gated/inj
python -u inj/contam_audit.py $OUTPUT_DIR large_v21=$G/v2_trainval_soft.parquet base_v22=$G/v22/train.parquet,$G/v22/val.parquet \
  small_v27=$G/v27/train.parquet,$G/v27/val.parquet cand_v29=$G/v29/train.parquet,$G/v29/val.parquet \
  -- $R/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2/eval,$WORKSPACE/.gated/eval,$WORKSPACE/inj/evals_new,$WORKSPACE/.gated/eval_tool 2>&1 | grep --line-buffered -v Warn | tee $OUTPUT_DIR/logs/audit.log
[ -s $OUTPUT_DIR/summary.csv ] || exit 5
