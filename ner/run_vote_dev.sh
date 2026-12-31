#!/bin/bash
# usage: MODEL=... [NEWVLLM=1] [PROMPT_V=1] bash ner/run_vote_dev.sh -> $OUTPUT_DIR/vote_dev.json (teacher with/without thinking, single and voted, on UNER dev)
mkdir -p $OUTPUT_DIR/logs
exec > >(tee $OUTPUT_DIR/logs/vote.log) 2>&1
source scripts/gpu_ok.sh
# NEWVLLM=1: fresh install of the current vLLM into /tmp (Qwen4 is newer than the saved 0.30.0 environment), saved as a tar for later jobs
if [ -n "$NEWVLLM" ]; then export SAVE_VLLM_TAR=$OUTPUT_DIR/vllmenv.tar; else VLLM_TAR=${TAR:-$(dirname $OUTPUT_DIR)/e5246a75-1a48-4e1c-a74f-e8a519648222/vllmenv.tar}; fi
source gen/vllm_env.sh
PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn python ner/teacher_vote.py eval $OUTPUT_DIR/vote_dev.json ner/uner/dev 300 2>&1 | grep --line-buffered -vE "it/s\]|%\||INFO|WARNING"
[ -s $OUTPUT_DIR/vote_dev.json ] || exit 5
