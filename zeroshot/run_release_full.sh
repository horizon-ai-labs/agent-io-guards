#!/bin/bash
# usage: SRC=<model dir> BASE=<hub id> bash zeroshot/run_release_full.sh  (release dir + ONNX + gather-int8 + zero-shot check)
set -eo pipefail
OUT0=$OUTPUT_DIR
OUTPUT_DIR=$OUT0/build bash zeroshot/run_release_build.sh
SRC=$OUT0/build/model OUTPUT_DIR=$OUT0 bash zeroshot/requant_check.sh
