#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> IN=<inserts.parquet> bash web/run_check_inserts.sh -> $OUTPUT_DIR/{inserts,scores}.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL IN OUT=$OUTPUT_DIR
python web/check_inserts.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/inserts.parquet ]
