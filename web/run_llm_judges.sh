#!/bin/bash
# CPU job: IN=test.parquet MODELS="a b@low" [CONC per model: PER=12 HOURS=1.2 OUT_DIR=<earlier dir, to fill gaps>] bash web/run_llm_judges.sh -> judge_<model>.jsonl (web/llm_judges.py)
mkdir -p $OUTPUT_DIR/logs; set -a; source .secrets/openrouter.env; set +a; ulimit -n 8192; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 IN MODELS PER HOURS LIMIT; export OUT_DIR=${OUT_DIR:-$OUTPUT_DIR/judges}
python3 web/llm_judges.py 2>&1 | tee $OUTPUT_DIR/logs/judges.log
