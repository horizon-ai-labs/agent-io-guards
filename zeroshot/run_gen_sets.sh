#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> DOCS=<docs.parquet> N=<sets> SHARD=i bash zeroshot/run_gen_sets.sh -> $OUTPUT_DIR/rows_$SHARD.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL DOCS N SHARD OUT=$OUTPUT_DIR
python zeroshot/gen_sets.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/rows_$SHARD.parquet ]
