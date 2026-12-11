#!/bin/bash
# usage: DATA=<dir> BASE=jhu-clsp/mmBERT-small EXTRA="..." bash stars/run_train.sh  (teacher star distributions -> stars/evals)
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
LABELS="1 star,2 stars,3 stars,4 stars,5 stars" PCOLS=p1,p2,p3,p4,p5 python sentiment/train_sent.py --base ${BASE:-jhu-clsp/mmBERT-small} --data $DATA \
  --out $OUTPUT_DIR/model --max_len 384 $EXTRA 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/train.log
python stars/eval_stars.py --models $OUTPUT_DIR/model --evals stars/evals --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
