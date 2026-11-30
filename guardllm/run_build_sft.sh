#!/bin/bash
# GPU job: build + decontaminate the guard-LLM SFT set (guardllm/build_sft.py). BRAW = policy data raw.parquet.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs; source scripts/env.sh
python3 -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
export HF_HOME=${TMPDIR:-/tmp}/hf
python3 guardllm/build_sft.py $OUTPUT_DIR $BRAW $WORKSPACE/.gated/inj/v27/train.parquet ${ARGS:-} 2>&1 | grep -v Warn | tee $OUTPUT_DIR/logs/build.log
[ -s $OUTPUT_DIR/train.parquet ] || exit 5
