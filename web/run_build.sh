#!/bin/bash
# CPU job: web/build_web.py -> $OUTPUT_DIR/data
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -m pip install -q --target /tmp/webpk_$$ warcio html2text lxml charset-normalizer six; export PYTHONPATH=/tmp/webpk_$$:$PYTHONPATH
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python web/build_web.py $OUTPUT_DIR/data $ARGS 2>&1 | tee $OUTPUT_DIR/logs/build.log
rm -rf /tmp/webpk_$$
