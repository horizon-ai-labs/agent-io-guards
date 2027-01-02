#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<dir> EVALS=a.json,b.json bash zeroshot/run_teacher_eval.sh -> $OUTPUT_DIR/teacher.json
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1; source scripts/gpu_ok.sh; VLLM_TAR=$TAR; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL EVALS PER OUT=$OUTPUT_DIR
python zeroshot/teacher_eval.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; [ -s $OUTPUT_DIR/teacher.json ]
