#!/bin/bash
# one GPU: SRC=<model dir> BASE=<hub id> NATIVE=<native-label evals> bash zeroshot/run_release_v2.sh -> $OUTPUT_DIR/model (release directory with model_uint8.onnx, config and tokenizer fixes) and the as-shipped evals in $OUTPUT_DIR/eval*.json
set -eo pipefail; mkdir -p $OUTPUT_DIR/logs
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh; export PYTHONDONTWRITEBYTECODE=1
bash zeroshot/run_release_full.sh 2>&1 | tee $OUTPUT_DIR/logs/build.log; D=$OUTPUT_DIR/model
python release/fix_rope_config.py $D; python release/fix_tokenizer_truncation.py $D; python release/add_uint8_onnx.py $D 2>&1 | grep -v "root \[INFO\]\|pthread"
for x in "zeroshot/evals eval" "zeroshot/evals2 eval2" "$NATIVE eval_native" "zeroshot/evals_fresh eval_fresh"; do set -- $x; python zeroshot/evaluate_zs.py --models $D --evals $1 --out $OUTPUT_DIR/$2.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log; done
