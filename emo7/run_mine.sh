#!/bin/bash
# GPU job: mine FineWeb-2 lines for Product 30 emotions (emo7/mine_emo.py), then decontaminate against BRIGHTER test sets (scripts/decontam.py).
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
export HF_HOME=${TMPDIR:-/tmp}/hf PYTHONDONTWRITEBYTECODE=1
python emo7/mine_emo.py $OUTPUT_DIR 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/mine.log
python scripts/decontam.py --train $OUTPUT_DIR/mined.parquet --eval emo7/evals/*.parquet --out $OUTPUT_DIR/mined_clean.parquet \
  --report $OUTPUT_DIR/decontam.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/decontam.log
