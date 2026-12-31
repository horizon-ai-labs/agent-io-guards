#!/bin/bash
# NGPU GPUs: NGPU=4 IN=<passages.parquet> SHARDS="1 3 5 7" NSHARD=8 bash rerank/run_gen_queries_multi.sh -> $OUTPUT_DIR/q/q_<shard>.jsonl (one shard per GPU, written after every chunk)
export GPU_ANY=1; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs
VLLM_TAR=$(dirname $OUTPUT_DIR)/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn IN NSHARD OUT=$OUTPUT_DIR/q CHUNK=${CHUNK:-4000}; IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"; read -ra Q <<< "$SHARDS"; PIDS=()
worker() { local rc=0 k; for ((k = $1; k < ${#Q[@]}; k += ${#G[@]})); do CUDA_VISIBLE_DEVICES=${G[$1]} SHARD=${Q[$k]} python rerank/gen_queries.py > $OUTPUT_DIR/logs/gen_${Q[$k]}.log 2>&1 || rc=1; done; return $rc; }
for ((i = 0; i < ${#G[@]}; i++)); do worker $i & PIDS+=($!); sleep 30; done
rc=0; for p in ${PIDS[@]}; do wait $p || rc=1; done; exit $rc
