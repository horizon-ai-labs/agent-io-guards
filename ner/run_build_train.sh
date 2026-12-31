#!/bin/bash
# usage: LABELS="a.jsonl ..." [AUG=0] BASE=... EXTRA="..." bash ner/run_build_train.sh -> $OUTPUT_DIR/data (ner/build_ner2.py), model and evaluations (ner/run_train.sh)
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
source scripts/gpu_ok.sh
AUG=${AUG:-0} NPROC=8 python ner/build_ner2.py $OUTPUT_DIR/data $LABELS 2>&1 | tee $OUTPUT_DIR/logs/build.log
DATA=$OUTPUT_DIR/data bash ner/run_train.sh
