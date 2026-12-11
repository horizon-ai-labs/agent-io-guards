#!/bin/bash
# GPU job: mine review-like FineWeb-2 lines (stars/mine_reviews.py), then decontaminate against stars/evals (scripts/decontam.py).
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
export HF_HOME=${TMPDIR:-/tmp}/hf PYTHONDONTWRITEBYTECODE=1
python stars/mine_reviews.py $OUTPUT_DIR 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/mine.log
python scripts/decontam.py --train $OUTPUT_DIR/cand.parquet --eval stars/evals/*.parquet --out $OUTPUT_DIR/cand_clean.parquet \
  --report $OUTPUT_DIR/decontam.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/decontam.log
