#!/bin/bash
# NGPU GPUs: BASE=<reranker> LONG=<scored parquets> LDOCS=<docs.parquet> [EXTRA="..."] bash rerank/run_train_long.sh -> $OUTPUT_DIR/model, then the short (384 tokens) and long (8192) dev sets
set -eo pipefail
export NGPU=${NGPU:-1}; source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=.gated/rr; S=$(ls $G/scored/*.parquet $G/scored_v1/*.parquet $G/scored_miracl/*.parquet $G/scored_webfaq/*.parquet | paste -sd,)
python -m torch.distributed.run --standalone --nproc_per_node $NGPU rerank/train_rr_long.py --base $BASE --long $LONG --long_docs $LDOCS --short ${SHORT:-$S} --short_docs $G/passages_v12.parquet --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]\|Warning" | tee $OUTPUT_DIR/logs/train.log
V=${CUDA_VISIBLE_DEVICES:-0}   # unset on some nodes; an empty value would hide the GPU
for x in "rerank/evals 512 64 short" "rerank/evals_long 8192 16 long"; do set -- $x
  CUDA_VISIBLE_DEVICES=${V%%,*} python rerank/eval_rerank.py --models $OUTPUT_DIR/model --evals $1 --max_len $2 --bs $3 --out $OUTPUT_DIR/eval_$4.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log; done
