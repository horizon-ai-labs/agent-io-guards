#!/bin/bash
# NGPU GPUs: DIR=<output directory of run_translate_rows.sh> bash zeroshot/run_score_rows.sh -> $OUTPUT_DIR/tr_<shard>.parquet with nll and nll_other, the files shared out over the GPUs
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -e
export NGPU=${NGPU:-1}; source scripts/gpu_ok.sh; source scripts/env.sh; export HF_HOME=${TMPDIR:-/tmp}/hf OUT=$OUTPUT_DIR HF_HUB_DISABLE_PROGRESS_BARS=1
M=google/madlad400-10b-mt; python - <<P
from huggingface_hub import snapshot_download
snapshot_download("$M", revision="9f2797629c31e69617186dbe5f0ca43bf662f36d", allow_patterns=["*.json", "*.safetensors", "spiece.model"])
P
export MODEL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('$M', revision='9f2797629c31e69617186dbe5f0ca43bf662f36d', local_files_only=True, allow_patterns=['*.json', '*.safetensors', 'spiece.model']))")
G=(${ALLOC//,/ }); F=($DIR/tr_*.parquet); P=()
for i in $(seq 0 $((NGPU - 1))); do ( for k in $(seq $i $NGPU $((${#F[@]} - 1))); do CUDA_VISIBLE_DEVICES=${G[$i]} ROWS=${F[$k]} python zeroshot/score_rows.py || exit 1; done ) > $OUTPUT_DIR/logs/score_$i.log 2>&1 & P+=($!); sleep 20; done
E=0; for p in ${P[@]}; do wait $p || E=1; done; tail -n 2 $OUTPUT_DIR/logs/score_*.log; exit $E
