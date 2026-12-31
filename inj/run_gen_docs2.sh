#!/bin/bash
# usage: N=1500 FAMILY=train SHARD=0 bash inj/run_gen_docs.sh -> $OUTPUT_DIR/docs2/docs2_<family>_<shard>.jsonl (inj/gen_docs2.py)
cd $WORKSPACE; mkdir -p $OUTPUT_DIR/logs
exec > >(tee $OUTPUT_DIR/logs/gen_docs2.log) 2>&1
python3 -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
R=$(dirname $OUTPUT_DIR)
VLLM_TAR=$R/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar source gen/vllm_env.sh
VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 OUT=$OUTPUT_DIR/docs2 python inj/gen_docs2.py 2>&1 | grep --line-buffered -vE "it/s\]|%\||INFO|WARNING"
[ -s $OUTPUT_DIR/docs2/docs2_${FAMILY:-train}_${SHARD:-0}.jsonl ] || { echo "no output"; exit 5; }
