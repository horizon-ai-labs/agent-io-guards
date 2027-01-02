#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> IN=<one-choice train.parquet> SHARD=i NSHARD=n [TEXTS=70000] bash zeroshot/run_score_sets.sh -> $OUTPUT_DIR/multi_sets$SHARD.parquet, input of run_multi_data.sh
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL IN SHARD NSHARD TEXTS=${TEXTS:-70000} OUT=$OUTPUT_DIR
python zeroshot/score_sets.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/multi_sets$SHARD.parquet ]
