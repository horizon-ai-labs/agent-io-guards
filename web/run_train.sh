#!/bin/bash
# GPU job: DATA=<job id with data/> [EXTRA="..."] bash web/run_train.sh -> $OUTPUT_DIR/model
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
source scripts/gpu_ok.sh
D=$(ls -d $(dirname $OUTPUT_DIR)/$DATA*/data); mkdir -p /tmp/web_$$; cp $D/{tokens.bin,index.parquet} /tmp/web_$$/
python web/train_web.py --data /tmp/web_$$ --out $OUTPUT_DIR/model $EXTRA 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/train.log
rm -rf /tmp/web_$$; [ -s $OUTPUT_DIR/model/dev.json ]
