#!/bin/bash
# 2 GPUs: TAR=<vllm env tar> MODEL=<Qwen4 dir> DATA=<build.py output> NGPU=2 bash release/label_sets/run_screen.sh -> $OUTPUT_DIR/screen_{0,1}.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh; G=(${ALLOC//,/ })
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL DATA SHARDS=$NGPU OUT=$OUTPUT_DIR
for i in $(seq 0 $((NGPU - 1))); do CUDA_VISIBLE_DEVICES=${G[$i]} SHARD=$i python release/label_sets/screen.py 2>&1 | grep --line-buffered -v "WARNING\|it/s" & done; wait
for i in $(seq 0 $((NGPU - 1))); do [ -s $OUTPUT_DIR/screen_$i.parquet ] || exit 1; done
