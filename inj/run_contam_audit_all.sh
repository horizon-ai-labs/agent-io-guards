#!/bin/bash
# usage: bash inj/run_contam_audit_all.sh -> $OUTPUT_DIR/summary.csv + items_<repo>.parquet (inj/contam_audit_all.py)
set -eo pipefail; cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
python -u inj/contam_audit_all.py release/evals/audit_map_nov2026.json $OUTPUT_DIR 2>&1 | grep --line-buffered -v Warn | tee $OUTPUT_DIR/logs/audit.log
[ -s $OUTPUT_DIR/summary.csv ] || exit 5
