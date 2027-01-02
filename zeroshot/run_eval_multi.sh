#!/bin/bash
# one GPU: MODELS=a,b [COMP=c,d] [EVALS=dir] bash zeroshot/run_eval_multi.sh -> $OUTPUT_DIR/multi.json (COMP: models of the gliner2 / gliclass libraries)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh; E=${EVALS:-zeroshot/evals_multi}; clean() { grep --line-buffered -vE "it/s\]|Warning"; }
python zeroshot/evaluate_multi.py --models $MODELS --evals $E --out $OUTPUT_DIR/multi.json 2>&1 | clean
[ -z "$COMP" ] && exit 0
T=/tmp/multi_$$; trap 'rm -rf $T' EXIT; pip install -q --target $T --no-deps gliner2==2.2.2 gliclass==0.1.22
PYTHONPATH=$T:$PYTHONPATH python zeroshot/evaluate_multi.py --models $COMP --evals $E --out $OUTPUT_DIR/multi.json 2>&1 | clean
