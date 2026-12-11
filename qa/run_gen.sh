#!/bin/bash
# usage: SHARD=i NSHARD=n bash qa/run_gen.sh  -> $OUTPUT_DIR/qa_gen_$SHARD.parquet
mkdir -p $OUTPUT_DIR/logs
exec > >(tee $OUTPUT_DIR/logs/gen.log) 2>&1
python3 -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
VLLM_TAR=$(dirname $OUTPUT_DIR)/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar source gen/vllm_env.sh
IN=$WORKSPACE/.gated/qa/gen_in.parquet OUT=$OUTPUT_DIR/qa_gen_$SHARD.parquet VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 \
  python qa/gen_qa.py 2>&1 | grep --line-buffered -vE "it/s\]|%\||INFO|WARNING"
