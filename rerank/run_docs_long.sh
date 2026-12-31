#!/bin/bash
# CPU job: [PER=3000] bash rerank/run_docs_long.sh -> $OUTPUT_DIR/data/{docs,windows}.parquet
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/docs.log) 2>&1
source scripts/env.sh; NPROC=${NPROC:-14} PYTHONDONTWRITEBYTECODE=1 python rerank/build_docs_long.py $OUTPUT_DIR/data ${PER:-3000}; [ -s $OUTPUT_DIR/data/windows.parquet ]
