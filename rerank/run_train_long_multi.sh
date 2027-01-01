#!/bin/bash
# NGPU GPUs, one run per GPU: NGPU=4 LONG= LDOCS= RUNS="name|BASE|extra options;name|BASE|..." bash rerank/run_train_long_multi.sh -> $OUTPUT_DIR/<name>/ as in rerank/run_train_long.sh
export GPU_ANY=1; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; ROOT=$OUTPUT_DIR; IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"; IFS=';' read -ra Q <<< "$RUNS"; PIDS=()
worker() { local rc=0 k n b x; for ((k = $1; k < ${#Q[@]}; k += ${#G[@]})); do IFS='|' read -r n b x <<< "${Q[$k]}"; mkdir -p $ROOT/$n
  CUDA_VISIBLE_DEVICES=${G[$1]} NGPU=1 OUTPUT_DIR=$ROOT/$n BASE=$b EXTRA="$x" bash rerank/run_train_long.sh > $ROOT/logs/$n.log 2>&1 || rc=1; done; return $rc; }
for ((i = 0; i < ${#G[@]}; i++)); do worker $i & PIDS+=($!); sleep 20; done
rc=0; for p in ${PIDS[@]}; do wait $p || rc=1; done; exit $rc
