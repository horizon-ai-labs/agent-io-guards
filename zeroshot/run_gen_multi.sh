#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> IN=<broad_in.parquet> SHARD=i NSHARD=n [SETS=2500 CALLS=3 PER=8 POOL=40000] bash zeroshot/run_gen_multi.sh -> $OUTPUT_DIR/multi_$SHARD.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL IN SHARD NSHARD SETS=${SETS:-2500} CALLS=${CALLS:-3} PER=${PER:-8} POOL=${POOL:-40000} OUT=$OUTPUT_DIR
python zeroshot/gen_multi.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/multi_$SHARD.parquet ]
