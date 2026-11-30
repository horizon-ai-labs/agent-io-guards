#!/bin/bash
# CPU job: generate the independent reranker claim set (claim/gen_rr_claim.py). OpenRouter key from git-ignored $WORKSPACE/.secrets.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs && source $WORKSPACE/.secrets/openrouter.env
python3 claim/gen_rr_claim.py $OUTPUT_DIR --workers 24 2>&1 | tee $OUTPUT_DIR/logs/gen.log
[ -s $OUTPUT_DIR/raw.parquet ] || exit 5
