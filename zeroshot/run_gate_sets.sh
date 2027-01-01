#!/bin/bash
# one GPU, ONCE per size: REF=<released model> RUNS=<seed 0 model dir>,<seed 1 model dir> NATIVE=<native-label evals> bash zeroshot/run_gate_sets.sh -> $OUTPUT_DIR/gate.txt (pre-registered 2027-01-01); GATE=zeroshot/gate_sets_v3.py for the v3 gate with zeroshot/evals_fresh2
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh
n=0; for e in zeroshot/evals zeroshot/evals2 $NATIVE zeroshot/evals_fresh $([ -n "$GATE" ] && echo zeroshot/evals_fresh2); do
  python zeroshot/evaluate_zs.py --models $REF,$RUNS --evals $e --out $OUTPUT_DIR/eval_$n.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"; n=$((n + 1)); done
python ${GATE:-zeroshot/gate_sets.py} $REF ${RUNS%%,*} ${RUNS##*,} $OUTPUT_DIR | tee $OUTPUT_DIR/gate.txt
