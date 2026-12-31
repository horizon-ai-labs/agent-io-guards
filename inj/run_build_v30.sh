#!/bin/bash
# one GPU: INSERTS=checked twins [PAIRS=30000 | RAW=dir of a finished build] bash inj/run_build_v30.sh -> $OUTPUT_DIR/data/{train,val}.parquet, data/eval/twins_*.parquet
# the whole training set (v2.7 rows and twins) is decontaminated against every injection eval set (scripts/decontam.py)
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/{logs,data}; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf
[ -n "$RAW" ] || { RAW=$OUTPUT_DIR/raw; python inj/build_v30.py $INSERTS $RAW --pairs ${PAIRS:-30000} $BUILD_EXTRA 2>&1 | tee $OUTPUT_DIR/logs/build.log; }
V2=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2
cp -r $RAW/val.parquet $RAW/eval $OUTPUT_DIR/data/
python scripts/decontam.py --train $RAW/train.parquet --eval $V2/eval/*.parquet .gated/eval/*.parquet .gated/eval_tool/*.parquet --out $OUTPUT_DIR/data/train.parquet --report $OUTPUT_DIR/logs/decontam.json 2>&1 | grep --line-buffered -v "it/s\]" | tail -n 40 | tee $OUTPUT_DIR/logs/decontam.log
ls -la $OUTPUT_DIR/data $OUTPUT_DIR/data/eval
