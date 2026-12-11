#!/bin/bash
# GPU job: baseline star raters + Qwen teacher on stars/evals (eval only).
set -eo pipefail
cd $WORKSPACE; mkdir -p $OUTPUT_DIR/logs
( source scripts/env.sh; python -c "import torch; torch.zeros(1).cuda()" || exit 4
  python stars/eval_stars.py --models nlptown/bert-base-multilingual-uncased-sentiment,tabularisai/multilingual-sentiment-analysis,LiYuan/amazon-review-sentiment-analysis \
    --evals stars/evals --out $OUTPUT_DIR/baselines.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/baselines.log )
VLLM_TAR=$(dirname $OUTPUT_DIR)/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar source gen/vllm_env.sh > $OUTPUT_DIR/logs/vllm_env.log 2>&1
VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 python stars/teacher_stars.py eval $OUTPUT_DIR/teacher.json stars/evals 2>&1 | grep --line-buffered -vE "it/s\]|%\||INFO|WARNING" | tee $OUTPUT_DIR/logs/teacher.log
