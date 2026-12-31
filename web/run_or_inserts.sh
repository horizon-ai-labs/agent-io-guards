#!/bin/bash
# CPU job: twin snippets from open-weight writers (WRITERS="a b", MIT / Apache-2.0 only), N requests of 5 pairs each -> $OUTPUT_DIR/raw/raw_*.jsonl (seed = SEED0 + position in the list)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/raw; set -a; source .secrets/openrouter.env; set +a; ulimit -n 8192; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; s=${SEED0:-10}
for m in ${WRITERS:-deepseek/deepseek-v4.1-flash z-ai/glm-5.3-flash@low xiaomi/mimo-v2.6-flash prime-intellect/intellect-4@low inclusionai/ling-3.2-flash}; do
  s=$((s+1)); MODEL=$m SEED=$s OUT_DIR=$OUTPUT_DIR/raw N=${N:-5000} CONC=${CONC:-25} HOURS=${GEN_HOURS:-2} BUDGET=${BUDGET:-40} python3 web/or_inserts.py > $OUTPUT_DIR/logs/$(basename $m).log 2>&1 &
done
wait; tail -qn1 $OUTPUT_DIR/logs/*.log; wc -l $OUTPUT_DIR/raw/*.jsonl
