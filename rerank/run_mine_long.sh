#!/bin/bash
# one GPU: DOCS=<dir with docs.parquet> QDIRS="<dirs with q_*.jsonl>" [N=queries] bash rerank/run_mine_long.sh -> $OUTPUT_DIR/data/{mined,docs}.parquet, both cleaned against the evaluation sets first
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data $OUTPUT_DIR/qall; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf
i=0; for q in $QDIRS; do for f in $q/q_*.jsonl; do cp $f $OUTPUT_DIR/qall/$((i++))_$(basename $f); done; done
python rerank/decontam_long.py $DOCS $OUTPUT_DIR/qall $OUTPUT_DIR/clean 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/decontam.log
python rerank/mine_long.py $OUTPUT_DIR/clean $OUTPUT_DIR/clean/q $OUTPUT_DIR/data $N 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/mine.log
