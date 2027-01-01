#!/bin/bash
# usage: TEACHER=<model dir> DATA=<zs data dir> bash zeroshot/run_score_soft.sh -> $OUTPUT_DIR/zs_soft
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
python zeroshot/score_soft.py $TEACHER $DATA $OUTPUT_DIR/zs_soft 2>&1 | grep --line-buffered -v Warning | tee $OUTPUT_DIR/logs/score.log
