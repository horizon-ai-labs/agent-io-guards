#!/bin/bash
# usage: MODELS=a,b N=150 PROMPT_V=1 bash ner/run_or_eval.sh  (CPU job) -> $OUTPUT_DIR/or_teachers.json
mkdir -p $OUTPUT_DIR/logs; set -a; source .secrets/openrouter.env; set +a
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 ner/or_teacher.py eval $OUTPUT_DIR/or_teachers.json ner/uner/dev ${N:-150} $MODELS 2>&1 | tee $OUTPUT_DIR/logs/or.log
