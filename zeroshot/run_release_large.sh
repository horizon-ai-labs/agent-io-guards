#!/bin/bash
# usage: SRC=<model dir> BASE=BAAI/bge-m3 bash zeroshot/run_release_large.sh
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python zeroshot/build_release_dir.py $SRC $BASE $OUTPUT_DIR/build 2>&1 | grep --line-buffered -v Warning | tee $OUTPUT_DIR/logs/build.log
python zeroshot/export_onnx_large.py $OUTPUT_DIR/build 2>&1 | grep --line-buffered -v -E "Warning|pthread" | tee $OUTPUT_DIR/logs/export.log
echo '{}' > $OUTPUT_DIR/build/onnx_sweep.json
KEEP_Q=1 SRC=$OUTPUT_DIR/build bash zeroshot/requant_check.sh
rm -rf $OUTPUT_DIR/build
