#!/bin/bash
# 1 GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> DATA=<build.py output> SCREEN=<output of run_screen.sh> bash release/label_sets/run_screen2.sh -> $OUTPUT_DIR/{texts2,sets2}.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL DATA SCREEN OUT=$OUTPUT_DIR
python release/label_sets/screen2.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/texts2.parquet ] && [ -s $OUTPUT_DIR/sets2.parquet ]
