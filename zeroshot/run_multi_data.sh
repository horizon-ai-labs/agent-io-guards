#!/bin/bash
# one GPU: TAR=<vllm env tar> MODEL=<Qwen4 dir> ROWS="multi_0.parquet multi_1.parquet ..." bash zeroshot/run_multi_data.sh -> $OUTPUT_DIR/data/train.parquet (several-label rows: screened, without near-duplicates of any test text)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/data; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export NGPU=1 PYTHONDONTWRITEBYTECODE=1; source scripts/gpu_ok.sh; D=$OUTPUT_DIR/data
( source scripts/env.sh; python zeroshot/multi_data.py rows $D $ROWS ) || exit 1
( VLLM_TAR=$TAR; source gen/vllm_env.sh; export VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL DATA=$D SHARD=0 SHARDS=1 OUT=$D SCREEN=$D
  for s in screen screen2; do python release/label_sets/$s.py 2>&1 | grep --line-buffered -v "WARNING\|it/s"; done )
[ -s $D/sets2.parquet ] || exit 1
source scripts/env.sh; set -eo pipefail; python zeroshot/multi_data.py filter $D $D $D/rows.parquet
python scripts/decontam.py --train $D/rows.parquet --eval $(ls zeroshot/evals/*.json zeroshot/evals2/*.json zeroshot/evals_fresh/*.json zeroshot/evals_fresh2/*.json zeroshot/evals_multi/*.json zeroshot/evals_multi_fresh/*.json | grep -v xnli) --out $D/train.parquet --report $D/decontam.json 2>&1 | grep -v "it/s"
