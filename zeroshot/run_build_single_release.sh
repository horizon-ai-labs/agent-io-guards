#!/bin/bash
# one GPU, or a CPU job with NGPU=0: SRC=<model dir> BASE=<hub id of the base model> bash zeroshot/run_build_single_release.sh -> $OUTPUT_DIR/model (release directory), $OUTPUT_DIR/onnx_check.json
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
[ "$NGPU" = 0 ] || { export NGPU=1; source scripts/gpu_ok.sh; }; source scripts/env.sh; export PYTHONDONTWRITEBYTECODE=1
python zeroshot/build_single_release.py $SRC $BASE $OUTPUT_DIR/model 2>&1 | grep --line-buffered -vE "root \[INFO\]|pthread|Warning"
