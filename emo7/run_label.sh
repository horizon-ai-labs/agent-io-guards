#!/bin/bash
# usage: LABEL_IN=... SHARD=i NSHARD=n bash emo7/run_label.sh -> $OUTPUT_DIR/emo7_lab_$SHARD.parquet (teacher 7-class p_*)
mkdir -p $OUTPUT_DIR/logs
exec > >(tee $OUTPUT_DIR/logs/label.log) 2>&1
python3 -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
VLLM_TAR=$(dirname $OUTPUT_DIR)/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar source gen/vllm_env.sh
LABEL_OUT=$OUTPUT_DIR/emo7_lab_$SHARD.parquet VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 \
  python emo7/teacher_emo7.py label 2>&1 | grep --line-buffered -vE "it/s\]|%\||INFO|WARNING"
