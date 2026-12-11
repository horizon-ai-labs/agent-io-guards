#!/bin/bash
# usage: SRC=<trained model dir> BASE=<hub id> bash stars/run_release_build.sh  (release dir + ONNX + gather-only int8 argmax check)
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python stars/build_release_dir.py $SRC $BASE $OUTPUT_DIR/model 2>&1 | grep --line-buffered -v Warning | tee $OUTPUT_DIR/logs/build.log
python train/export_onnx.py $OUTPUT_DIR/model 2>&1 | grep --line-buffered -v -E "Warning|pthread" | tee $OUTPUT_DIR/logs/export.log
MULTICLASS=1 QN=50 QMAX=450 GATHER_ONLY=1 MIN_AGREE=0.99 python train/quant_sweep.py $OUTPUT_DIR/model stars/evals 2>&1 | grep --line-buffered -v -E "pthread|WARNING" | tee $OUTPUT_DIR/logs/quant.log
rm -f $OUTPUT_DIR/model/onnx/model_fp16.onnx
ls -la $OUTPUT_DIR/model $OUTPUT_DIR/model/onnx
