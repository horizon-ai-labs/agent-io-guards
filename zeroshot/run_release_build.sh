#!/bin/bash
# usage: SRC=<model dir> BASE=<hub id> bash zeroshot/run_release_build.sh
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/ev
python - <<PY
import json, pandas as pd
rows = []
for n in ["massive", "sib200", "banking77", "agnews"]:
    d = json.load(open("$WORKSPACE/zeroshot/evals/%s.json" % n))
    for it in d["items"][::max(1, len(d["items"]) // 100)][:100]:
        rows.append(it["text"] + " " + d["template"].format(d["labels"][it["gold"]]))
pd.DataFrame({"text": rows}).to_parquet("$OUTPUT_DIR/ev/zs.parquet")
PY
python zeroshot/build_release_dir.py $SRC $BASE $OUTPUT_DIR/model 2>&1 | grep --line-buffered -v Warning | tee $OUTPUT_DIR/logs/build.log
python train/export_onnx.py $OUTPUT_DIR/model 2>&1 | grep --line-buffered -v -E "Warning|pthread" | tee $OUTPUT_DIR/logs/export.log
GATHER_ONLY=1 python train/quant_sweep.py $OUTPUT_DIR/model $OUTPUT_DIR/ev 2>&1 | grep --line-buffered -v -E "pthread|WARNING" | tee $OUTPUT_DIR/logs/quant.log
rm -f $OUTPUT_DIR/model/onnx/model_fp16.onnx
