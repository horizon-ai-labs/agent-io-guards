#!/bin/bash
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
export HF_HOME=/tmp/hf OUT=$OUTPUT_DIR/pii_v0
python pii/build_pii_v0.py 2>&1 | grep --line-buffered -vE "it/s\]|Generating|Downloading" | tee $OUTPUT_DIR/logs/build.log
