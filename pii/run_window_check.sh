#!/bin/bash
# CPU: MODELS="a b" bash pii/run_window_check.sh  - shared stack, then a private venv with an older transformers
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; export HF_HOME=/tmp/hf_wc
python pii/window_check.py $MODELS 2>&1 | tee $OUTPUT_DIR/logs/shared.log || true
python -m venv /tmp/wc457 && PYTHONNOUSERSITE=1 /tmp/wc457/bin/pip -q install "transformers==4.57.0" torch --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3
PYTHONNOUSERSITE=1 /tmp/wc457/bin/python pii/window_check.py $MODELS 2>&1 | tee $OUTPUT_DIR/logs/v457.log || true
rm -rf /tmp/wc457
