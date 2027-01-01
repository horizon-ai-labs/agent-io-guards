#!/bin/bash
# usage: N_C=<per shard> SHARDS="0 1 2 3" bash zeroshot/run_prep2.sh -> $OUTPUT_DIR/passages_<i>.json
set -eo pipefail
mkdir -p $OUTPUT_DIR/logs
export HF_HOME=/tmp/hf
for s in $SHARDS; do
  SHARD=$s python3 zeroshot/gen_zeroshot_v2.py prep $OUTPUT_DIR/passages_$s.json 2>&1 | grep --line-buffered -vE "it/s\]|Resolving|%\|" | tee -a $OUTPUT_DIR/logs/prep.log
done
