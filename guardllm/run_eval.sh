#!/bin/bash
# GPU job: guard benchmarks for one or more "MODEL FORMAT [extra args]" specs given in $SPECS (';'-separated).
# VLLM_TAR: reuse a saved vLLM env; SAVE_VLLM_TAR: save one. CLAIM_PUBLIC: injection claim set public half (optional).
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs
nvidia-smi -L || exit 4
source gen/vllm_env.sh > $OUTPUT_DIR/logs/vllm_env.log 2>&1; tail -3 $OUTPUT_DIR/logs/vllm_env.log   # no pipe: a piped source runs in a subshell and loses PATH
IFS=';' read -ra S <<< "$SPECS"
for spec in "${S[@]}"; do
  set -- $spec; name=$(echo $1 | tr '/' '_')
  python guardllm/eval_bench.py $1 $2 $OUTPUT_DIR/$name "${@:3}" 2>&1 | grep -v -i "warn" | tail -60 > $OUTPUT_DIR/logs/$name.log
done
ls $OUTPUT_DIR/*/metrics.json || exit 5
