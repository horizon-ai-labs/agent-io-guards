#!/bin/bash
# NGPU GPUs (default 1): BASE=<model> SETS=<train.parquet> NLI=<zs_soft/train.parquet> NATIVE=<native-label evals> [EXTRA="--lr 3e-5 --seed 0"] bash zeroshot/run_group.sh -> $OUTPUT_DIR/model and the development evals (never the fresh sets)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; source scripts/env.sh
python -m torch.distributed.run --standalone --nproc_per_node $NGPU zeroshot/train_group.py --base $BASE --sets $SETS --nli $NLI --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]"
V=${CUDA_VISIBLE_DEVICES:-0}   # unset on some nodes; an empty value would hide the GPU
ev() { CUDA_VISIBLE_DEVICES=${V%%,*} python zeroshot/evaluate_zs.py --models $OUTPUT_DIR/model --evals $1 --out $OUTPUT_DIR/$2.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning"; }
ev zeroshot/evals eval; ev zeroshot/evals2 eval2; ev $NATIVE eval_native
