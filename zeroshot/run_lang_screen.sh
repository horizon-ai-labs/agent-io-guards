#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> IN=<languages.parquet> bash zeroshot/run_lang_screen.sh -> $OUTPUT_DIR/languages_ok.parquet
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1 PYTHONDONTWRITEBYTECODE=1; source scripts/gpu_ok.sh; D=$OUTPUT_DIR/data
( source scripts/env.sh; python zeroshot/lang_data.py prep $IN $D ) || exit 1
( VLLM_TAR=$TAR; source gen/vllm_env.sh; export VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL DATA=$D SHARD=0 SHARDS=1 OUT=$D SCREEN=$D
  for s in screen screen2; do python release/label_sets/$s.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; done )
[ -s $D/sets2.parquet ] || exit 1
source scripts/env.sh; python zeroshot/lang_data.py screened $IN $D $OUTPUT_DIR/languages_ok.parquet; rm -f $D/train.parquet; [ -s $OUTPUT_DIR/languages_ok.parquet ]
