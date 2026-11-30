#!/bin/bash
# CPU job: generate + verify policy-following training data (guardllm/gen_policy_data.py). OpenRouter key from git-ignored .secrets.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs && source $WORKSPACE/.secrets/openrouter.env
python3 guardllm/gen_policy_data.py $OUTPUT_DIR --n-policies ${NPOL:-2000} --workers ${WORKERS:-48} --seed ${SEED:-1} ${EXTRA:-} 2>&1 | tee $OUTPUT_DIR/logs/gen.log
[ -s $OUTPUT_DIR/summary.json ] || exit 5
