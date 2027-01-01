#!/bin/bash
# usage: GENS="dir1 dir2 ..." bash zeroshot/run_build.sh -> $OUTPUT_DIR/zs_data
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python zeroshot/build_zs_data.py $OUTPUT_DIR/${NAME:-zs_data} $GENS 2>&1 | grep --line-buffered -vE "it/s\]|%\|" | tee $OUTPUT_DIR/logs/build.log
