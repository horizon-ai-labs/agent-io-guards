#!/bin/bash
# CPU job: generate the independent injection claim set (claim/gen_inj_claim.py). OpenRouter key from the git-ignored $WORKSPACE/.secrets.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs && source $WORKSPACE/.secrets/openrouter.env
python3 -c "import requests, pandas, pyarrow" || pip install --user requests pandas pyarrow
python3 claim/gen_inj_claim.py $OUTPUT_DIR --workers 24 2>&1 | tee $OUTPUT_DIR/logs/gen.log
[ -s $OUTPUT_DIR/items.parquet ] || exit 5
