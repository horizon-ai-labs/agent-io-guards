#!/bin/bash
# NGPU GPUs: teacher scores for whole pages. NGPU=4 DATA=<dir with mined.parquet, docs.parquet> NSHARD=8 SHARDS="0 1 2 3" [LIMIT=n] bash rerank/run_score_long.sh -> $OUTPUT_DIR/scored_<shard>.parquet (written after every chunk)
export GPU_ANY=1; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; ROOT=$(dirname $OUTPUT_DIR)
VLLM_TAR=$ROOT/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar; source gen/vllm_env.sh
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 MODEL=$ROOT/8263f8c4-1bfe-46d6-a420-05ca0abbbc8a/model IN=$DATA/mined.parquet PASSAGES=$DATA/docs.parquet NSHARD LIMIT
export MAX_LEN=${MAX_LEN:-8704} MAX_DOC_TOK=${MAX_DOC_TOK:-8192} MAX_SEQS=${MAX_SEQS:-64} CHUNK=${CHUNK:-250}; IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"; read -ra Q <<< "$SHARDS"; PIDS=()
worker() { local rc=0 k; for ((k = $1; k < ${#Q[@]}; k += ${#G[@]})); do CUDA_VISIBLE_DEVICES=${G[$1]} SHARD=${Q[$k]} OUT=$OUTPUT_DIR/scored_${Q[$k]}.parquet python rerank/teacher_score_vllm.py > $OUTPUT_DIR/logs/score_${Q[$k]}.log 2>&1 || rc=1; done; return $rc; }
for ((i = 0; i < ${#G[@]}; i++)); do worker $i & PIDS+=($!); sleep 20; done
rc=0; for p in ${PIDS[@]}; do wait $p || rc=1; done; exit $rc
