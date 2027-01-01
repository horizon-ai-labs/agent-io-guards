#!/bin/bash
# NGPU GPUs: SETS=<train.parquet> PER=3000 [FIRST=0 NSHARD=NGPU] bash zeroshot/run_translate_rows.sh -> $OUTPUT_DIR/tr_<shard>.parquet, one shard per GPU from FIRST on
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -e
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; source scripts/env.sh; export HF_HOME=${TMPDIR:-/tmp}/hf SETS PER OUT=$OUTPUT_DIR NSHARD=${NSHARD:-$NGPU} HF_HUB_DISABLE_PROGRESS_BARS=1
M=google/madlad400-10b-mt; python - <<P
from huggingface_hub import snapshot_download
snapshot_download("$M", revision="9f2797629c31e69617186dbe5f0ca43bf662f36d", allow_patterns=["*.json", "*.safetensors", "spiece.model"])
P
export MODEL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('$M', revision='9f2797629c31e69617186dbe5f0ca43bf662f36d', local_files_only=True, allow_patterns=['*.json', '*.safetensors', 'spiece.model']))")
G=(${ALLOC//,/ }); P=()
for i in $(seq 0 $((NGPU - 1))); do s=$((${FIRST:-0} + i)); CUDA_VISIBLE_DEVICES=${G[$i]} SHARD=$s python zeroshot/translate_rows.py > $OUTPUT_DIR/logs/tr_$s.log 2>&1 & P+=($!); sleep 20; done
F=0; for p in ${P[@]}; do wait $p || F=1; done; tail -n 2 $OUTPUT_DIR/logs/tr_*.log; exit $F
