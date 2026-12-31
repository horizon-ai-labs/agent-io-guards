#!/bin/bash
# usage: MODEL=... TAR=<vllm env tar> IN=... FIRST=<first shard> NSHARD=<total> [K=3 THINK=1 EFFORT=high] [PREV=<output dir to resume from>] bash ner/run_vote_label.sh
# (K=3 at high effort: dev F1 as good as K=5 at low effort, with fewer tokens.) One labelling process per GPU: shards FIRST, FIRST+1, ... -> $OUTPUT_DIR/votes_<shard>.jsonl
mkdir -p $OUTPUT_DIR/logs
exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=${NGPU:?GPUs requested}; GPU_ANY=1; source scripts/gpu_ok.sh; echo "[gpu] using $CUDA_VISIBLE_DEVICES"
VLLM_TAR=$TAR; source gen/vllm_env.sh
export K=${K:-3} THINK=${THINK:-1} EFFORT=${EFFORT:-high} MAX_THINK=${MAX_THINK:-5000} NSHARD PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd,)}"
one() {   # GPU SHARD
  [ -n "$PREV" ] && cp $PREV/votes_$2.jsonl $OUTPUT_DIR/
  CUDA_VISIBLE_DEVICES=$1 SHARD=$2 OUT=$OUTPUT_DIR/votes_$2.jsonl python ner/teacher_vote.py label > $OUTPUT_DIR/logs/shard_$2.log 2>&1
}
P=(); n=${#G[@]}; S=($SHARDS)   # SHARDS="5 13": GPU i takes every n-th shard of the list, one after the other (a dead GPU delays shards instead of losing them)
[ -z "$SHARDS" ] && for i in ${!G[@]}; do S+=($((FIRST + i))); done
for i in ${!G[@]}; do
  ( r=0; for ((k = i; k < ${#S[@]}; k += n)); do one ${G[$i]} ${S[$k]} || r=5; done; exit $r ) &
  P+=($!); sleep 45
done
r=0; for p in ${P[@]}; do wait $p || r=5; done
wc -l $OUTPUT_DIR/votes_*.jsonl; exit $r
