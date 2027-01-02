#!/bin/bash
# no GPU: bash zeroshot/run_fetch_languages.sh -> $OUTPUT_DIR/languages.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1
export HF_HOME=${TMPDIR:-/tmp}/hf HF_HUB_DISABLE_PROGRESS_BARS=1
python3 zeroshot/fetch_languages.py $OUTPUT_DIR/languages.parquet ${WEB:-4000} ${SHORT:-1500}; [ -s $OUTPUT_DIR/languages.parquet ]
