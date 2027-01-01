#!/bin/bash
# CPU work: [SIZES="small base"] bash release/run_guard_uint8.sh -> $OUTPUT_DIR/guard_uint8/<size>/{onnx/model_uint8.onnx,check.json}: builds the uint8 file of each guard and compares flagged shares with the float file on labelled sets
source scripts/env.sh; D=$OUTPUT_DIR/guard_uint8; mkdir -p $D; exec > $D/main.log 2>&1; set -e
export HF_HOME=${TMPDIR:-/tmp}/hf HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES= GUARD_EVAL=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2/eval
for s in ${SIZES:-small base}; do
  R=Horizon-Labs/prompt-injection-guard-$s; mkdir -p $D/$s/onnx; python -c "import sys; from huggingface_hub import hf_hub_download as g; import shutil; shutil.copy(g('$R', 'onnx/model.onnx'), '$D/$s/onnx/model.onnx')"
  python release/add_uint8_onnx.py $D/$s; rm $D/$s/onnx/model.onnx; python release/guard_uint8_check.py $R $D/$s/onnx/model_uint8.onnx $D/$s/check.json
done
