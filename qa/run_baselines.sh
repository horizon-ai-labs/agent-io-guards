#!/bin/bash
# GPU job: evaluate baseline QA models on qa/evals (built locally by qa/build_evals.py).
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || exit 4
python qa/eval_qa.py --models deepset/xlm-roberta-base-squad2,timpal0l/mdeberta-v3-base-squad2,deepset/xlm-roberta-large-squad2,deepset/roberta-base-squad2 \
  --evals qa/evals --out $OUTPUT_DIR/baselines.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/baselines.log
