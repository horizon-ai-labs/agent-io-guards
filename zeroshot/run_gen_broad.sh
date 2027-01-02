#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> IN=<prep.parquet> SHARD=i NSHARD=n [SETS=1000] bash zeroshot/run_gen_broad.sh -> $OUTPUT_DIR/broad_$SHARD.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL IN SHARD NSHARD SETS=${SETS:-1000} LANGSET OUT=$OUTPUT_DIR
python zeroshot/gen_broad.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/broad_$SHARD.parquet ]
