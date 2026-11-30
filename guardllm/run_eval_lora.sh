#!/bin/bash
# GPU job: merge each Tinker adapter (JOBS = training job ids) into Qwen3.5-4B (shared stack: transformers + peft), then score the merged
# model with vLLM on all guard benchmarks (guardllm/eval_bench.py, format "ours"). Merged weights stay in $OUTPUT_DIR/merged_<job>.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs; R=$(dirname $OUTPUT_DIR)
nvidia-smi -L || exit 4
export HF_HOME=${TMPDIR:-/tmp}/hf
for j in $JOBS; do
  python3 guardllm/merge_lora.py $(ls -d $R/$j*)/adapter $OUTPUT_DIR/merged_$j 2>&1 | grep -v -i warn | tail -5 | tee $OUTPUT_DIR/logs/merge_$j.log
done
source gen/vllm_env.sh > $OUTPUT_DIR/logs/vllm_env.log 2>&1
for j in $JOBS; do
  [ -f $OUTPUT_DIR/merged_$j/config.json ] || { echo "no merged model for $j"; continue; }
  python guardllm/eval_bench.py $OUTPUT_DIR/merged_$j ours $OUTPUT_DIR/eval_$j 2>&1 | grep -v -i "warn" | tail -60 > $OUTPUT_DIR/logs/eval_$j.log
done
ls $OUTPUT_DIR/eval_*/metrics.json || exit 5
