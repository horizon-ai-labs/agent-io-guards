#!/bin/bash
# CPU job, PII v2 data: 7 open-weight writers -> synthetic documents, then three teachers label them and the real passages (IN_REAL). N = requests per writer.
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/docs $OUTPUT_DIR/syn $OUTPUT_DIR/real; set -a; source .secrets/openrouter.env; set +a; ulimit -n 8192
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; T="thinkingmachines/inkling-2-small@low z-ai/glm-5.3-flash@low deepseek/deepseek-v4.1-flash"
label() { for m in $T; do IN=$1 OUT_DIR=$2 MODEL=$m CONC=${LCONC:-250} HOURS=$3 BUDGET=$4 python3 pii/or_pii.py label > $OUTPUT_DIR/logs/$(basename $2)_$(basename $m).log 2>&1 & done; }
label ${IN_REAL:-.gated/pii4/real.jsonl} $OUTPUT_DIR/real 7.5 90
for m in deepseek/deepseek-v4.1-flash z-ai/glm-5.3-flash@low xiaomi/mimo-v2.6-flash thinkingmachines/inkling-2-mini qwen/qwen4-35b-a3b prime-intellect/intellect-4@low inclusionai/ling-3.2-flash; do
  MODEL=$m OUT_DIR=$OUTPUT_DIR/docs N=${N:-5000} CONC=150 HOURS=${GEN_HOURS:-1.7} BUDGET=20 python3 pii/gen_docs.py > $OUTPUT_DIR/logs/gen_$(basename $m).log 2>&1 & G="$G $!"
done
wait $G; cat $OUTPUT_DIR/docs/docs_*.jsonl > $OUTPUT_DIR/syn.jsonl; wc -l $OUTPUT_DIR/syn.jsonl
label $OUTPUT_DIR/syn.jsonl $OUTPUT_DIR/syn 5.5 160; wait; tail -qn1 $OUTPUT_DIR/logs/*.log; wc -l $OUTPUT_DIR/{syn,real}/*.jsonl
