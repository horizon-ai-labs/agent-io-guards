#!/bin/bash
# one GPU: accuracy and speed of single-pass classifiers against our NLI models (OURS) on all development sets
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh
N=$(dirname $OUTPUT_DIR)/feb06e40-53c7-4eec-9c09-2bbdc295d871/native; EV=zeroshot/evals,zeroshot/evals2,zeroshot/evals_fresh
T=/tmp/single_$$; trap 'rm -rf $T' EXIT; pip install -q --target $T --no-deps gliner2==2.2.2 gliclass==0.1.22
PYTHONPATH=$T:$PYTHONPATH python zeroshot/evaluate_single.py --models ${MODELS:-fastino/GLiNER2.5-multi-Decide,fastino/GLiNER2.5-Decide,knowledgator/gliclass-x-base,knowledgator/gliclass-multilang-mini,knowledgator/gliclass-modern-base-v3.0} --evals $EV --out $OUTPUT_DIR/single.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
mkdir -p $OUTPUT_DIR/all; for d in ${EV//,/ }; do cp $d/*.json $OUTPUT_DIR/all/; done
python zeroshot/evaluate_zs.py --models ${OURS:-Horizon-Labs/multilingual-zeroshot-small,Horizon-Labs/multilingual-zeroshot-base} --evals $OUTPUT_DIR/all --out $OUTPUT_DIR/ours.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"
