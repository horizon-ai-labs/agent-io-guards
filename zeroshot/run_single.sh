#!/bin/bash
# NGPU GPUs (default 1): BASE=<encoder> SETS=<train.parquet of multilingual-zeroshot-label-sets> [EXTRA="--lr 5e-5 --seed 0"] bash zeroshot/run_single.sh -> $OUTPUT_DIR/model and the development evals (never evals_fresh2)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; source scripts/env.sh
python -m torch.distributed.run --standalone --nproc_per_node $NGPU zeroshot/train_single.py --base $BASE --sets $SETS --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]"
V=${CUDA_VISIBLE_DEVICES:-0}   # unset on some nodes; an empty value would hide the GPU
N=$(dirname $OUTPUT_DIR)/feb06e40-53c7-4eec-9c09-2bbdc295d871/native
for q in template none; do CUDA_VISIBLE_DEVICES=${V%%,*} python zeroshot/evaluate_single.py --models $OUTPUT_DIR/model --question $q --evals zeroshot/evals,zeroshot/evals2,zeroshot/evals_fresh,$N --out $OUTPUT_DIR/dev_$q.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"; done
