#!/bin/bash
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export HF_HOME=/tmp/hf_wc
python pii/redact_test.py $DEV "$@" 2>&1 | tee $OUTPUT_DIR/logs/shared.log
export PYTHONNOUSERSITE=1; python3 -m venv /tmp/rt; /tmp/rt/bin/pip -q install transformers==4.57.6 torch numpy --extra-index-url https://download.pytorch.org/whl/cpu
/tmp/rt/bin/python pii/redact_test.py $DEV "$@" 2>&1 | tee $OUTPUT_DIR/logs/v457.log; rm -rf /tmp/rt
