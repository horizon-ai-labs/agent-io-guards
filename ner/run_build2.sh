#!/bin/bash
# usage: bash ner/run_build2.sh -> $OUTPUT_DIR/{aug0,aug1} (October Qwen labels: 8 web shards + newswire; ner/build_ner2.py). CPU job
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; O=$(dirname $OUTPUT_DIR)
F="$(ls $O/{e051793d,a16ea1e2,6da51b23,3eddb69f,0b9cf568,72f858bd}-*/ner_?.jsonl $O/{facae5d9,f222d01b}-*/ner_tail_?.jsonl)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
for a in 0 1; do AUG=$a python ner/build_ner2.py $OUTPUT_DIR/aug$a $F 2>&1 | tee $OUTPUT_DIR/logs/build$a.log; done
