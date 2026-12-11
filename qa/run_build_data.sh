#!/bin/bash
# GPU job: qa/build_data.py (decontamination embeds + TyDi QA download).  usage: GEN="<shard parquet paths>" bash qa/run_build_data.sh
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || exit 4
python qa/build_data.py $OUTPUT_DIR/data qa/evals $GEN 2>&1 | grep --line-buffered -vE "it/s\]|examples/s\]" | tee $OUTPUT_DIR/logs/build.log
