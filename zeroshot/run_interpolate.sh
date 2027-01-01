#!/bin/bash
# one GPU: OLD=<released model> RUNS="<model dir> ..." ALPHAS="0.3 0.5 0.7" NATIVE=<native-label evals> [MORE="zeroshot/evals_fresh eval_old_fresh"] bash zeroshot/run_interpolate.sh -> $OUTPUT_DIR/r<i>_a<alpha>/{model,eval*.json}; development sets only
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1 PYTHONDONTWRITEBYTECODE=1; source scripts/gpu_ok.sh; source scripts/env.sh; i=0
for r in $RUNS; do for a in $ALPHAS; do d=$OUTPUT_DIR/r${i}_a$a; python zeroshot/interpolate.py $OLD $r $a $d/model
  for x in "zeroshot/evals eval" "zeroshot/evals2 eval2" "$NATIVE eval_native" ${MORE:+"$MORE"}; do set -- $x; python zeroshot/evaluate_zs.py --models $d/model --evals $1 --out $d/$2.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"; done; done; i=$((i + 1)); done
