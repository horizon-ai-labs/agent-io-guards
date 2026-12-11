#!/bin/bash
# usage: DATA=<dir> BASE=jhu-clsp/mmBERT-small EXTRA="..." bash emo7/run_train.sh  (teacher 7-class distributions -> BRIGHTER eval)
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
LABELS=anger,disgust,fear,joy,neutral,sadness,surprise PCOLS=p_anger,p_disgust,p_fear,p_joy,p_neutral,p_sadness,p_surprise \
  python sentiment/train_sent.py --base ${BASE:-jhu-clsp/mmBERT-small} --data $DATA --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/train.log
python emo7/eval_emo7.py --models $OUTPUT_DIR/model --evals emo7/evals --out $OUTPUT_DIR/eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
