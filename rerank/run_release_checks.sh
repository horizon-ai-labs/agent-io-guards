#!/bin/bash
# After run_release_build.sh: SMALL=<release dir> BASE=<release dir> bash rerank/run_release_checks.sh   (one GPU)
# -> $OUTPUT_DIR/release-{small,base} (final config.json and tokenizer.json), sentence-transformers snippet, the claim set ONCE per new release (FIN = finalize job id), whole documents against chunks on the MLDR development split.
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
for x in "small $SMALL" "base $BASE"; do set -- $x; cp -r $2 $OUTPUT_DIR/release-$1; python release/fix_rope_config.py $OUTPUT_DIR/release-$1; python release/fix_tokenizer_truncation.py $OUTPUT_DIR/release-$1; done   # the files to publish
SMALL=$OUTPUT_DIR/release-small; BASE=$OUTPUT_DIR/release-base
for M in $SMALL $BASE; do M=$M bash rerank/run_st_check.sh 2>&1 | grep -v Warning | tee -a $OUTPUT_DIR/logs/st.log; done
F=$(ls -d $(dirname $OUTPUT_DIR)/$FIN*)
for sp in public sealed; do
  python rerank/eval_rerank.py --models $SMALL,$BASE --evals $F/${sp}_eval --out $OUTPUT_DIR/claim_rr_$sp.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/claim.log
done
[ -d rerank/evals_long ] && python rerank/chunk_compare.py --models $SMALL,$BASE,BAAI/bge-reranker-v2-m3 --evals rerank/evals_long --out $OUTPUT_DIR/chunks.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/chunks.log
