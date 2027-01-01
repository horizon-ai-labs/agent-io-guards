#!/bin/bash
# CPU job: SIZES="small base" TASKS="guard rerank zeroshot" bash release/run_quant_cpu.sh -> $OUTPUT_DIR/quant/<model>.json and the candidate files
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -e
source scripts/env.sh; export HF_HOME=${TMPDIR:-/tmp}/hf HF_HUB_DISABLE_PROGRESS_BARS=1 GUARD_EVAL=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2/eval; python -c "import onnx" || pip install --user --no-deps onnx
declare -A N=([guard]=prompt-injection-guard [rerank]=multilingual-reranker [zeroshot]=multilingual-zeroshot)
for s in ${SIZES:-small}; do for t in ${TASKS:-guard rerank zeroshot}; do python release/quant_cpu.py $t $OUTPUT_DIR/quant Horizon-Labs/${N[$t]}-$s; done; done
