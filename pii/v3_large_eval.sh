#!/bin/bash
# PII v3 data with a given BASE (e.g. BAAI/bge-m3), then the combined external eval (same sets as job 14f2f96b).
set -eo pipefail
bash pii/v3.sh
MODELS=$OUTPUT_DIR/model bash pii/run_eval_pii_combo.sh
