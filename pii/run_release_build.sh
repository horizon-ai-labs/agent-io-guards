#!/bin/bash
# usage: SRC=<model dir> BASE=<hub id> EVP=<eval parquet> bash pii/run_release_build.sh
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python pii/build_release_dir.py $SRC $BASE $OUTPUT_DIR/model 2>&1 | grep --line-buffered -v Warning | tee $OUTPUT_DIR/logs/build.log
python pii/export_onnx_tok.py $OUTPUT_DIR/model $EVP 2>&1 | grep --line-buffered -v -E "Warning|pthread" | tee $OUTPUT_DIR/logs/export.log
