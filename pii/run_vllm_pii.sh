#!/bin/bash
# one GPU: TASK=eval|label|write TAR=<vllm env tar> MODEL=... (variables of pii/vllm_pii.py; OUT defaults to $OUTPUT_DIR/<task>.json[l]) bash pii/run_vllm_pii.sh
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL OUT=${OUT:-$OUTPUT_DIR/$TASK.jsonl}
python pii/vllm_pii.py $TASK 2>&1 | grep --line-buffered -v "WARNING\|it/s"
