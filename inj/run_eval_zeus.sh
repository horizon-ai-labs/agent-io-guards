#!/bin/bash
# one GPU: leaderboard submission fencio-labs/zeus-4b (discussion #3). It reads a text only inside its policy prompt (inj/submissions/zeus_wrap.json, from github.com/fencio-dev/zeus 2814df6, policy PROMPT_INJECTION).
# 1. leaderboard protocol (--normalize, 2,048-token windows that include the prompt, max over windows); 2. as its SDK does it (no normaliser, no windows, 25/75 cut at 2,048 tokens); 3. our base as the control
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs; source scripts/gpu_ok.sh; export HF_HOME=${TMPDIR:-/tmp}/hf HF_HUB_DISABLE_PROGRESS_BARS=1
V2=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2; G=$WORKSPACE/.gated; EV=$V2/eval,$G/eval,$G/claim_public_only; M=fencio-labs/zeus-4b
bash release/run_guard_uint8.sh & CPUJOB=$!   # unrelated CPU work of ours, in the same job because all job slots are in use
ev() { python train/evaluate.py --evals $EV "$@" 2>&1 | grep --line-buffered -v "it/s\]" | tee -a $OUTPUT_DIR/logs/main.log; }
Z="--models $M --revision 5caff8129d918312911c774ad19a0f70f5447727 --wrap inj/submissions/zeus_wrap.json --window 2048 --batch_tokens 65536"
ev --normalize $Z --out $OUTPUT_DIR/eval_norm.json
ev --normalize --models Horizon-Labs/prompt-injection-guard-base --out $OUTPUT_DIR/eval_norm.json
ev $Z --head_tail 2048 --out $OUTPUT_DIR/eval_shipped.json
wait $CPUJOB || echo "guard_uint8 failed, see guard_uint8/main.log"
