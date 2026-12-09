#!/bin/bash
# GPU job: reproduce an external prompt-injection leaderboard submission (MODELS, comma-separated Hub ids) with the leaderboard protocol
# (train/evaluate.py --normalize, all 12 sets incl. the gated Qualifire / Mindgard, + public half of the claim set), and once as shipped
# (no --normalize). Our base is the control (must match its leaderboard row).
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
V2=$(dirname $OUTPUT_DIR)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2; G=$WORKSPACE/.gated
EV=$V2/eval,$G/eval,$G/claim_public_only
python train/evaluate.py --normalize --evals $EV --models $MODELS,Horizon-Labs/prompt-injection-guard-base --out $OUTPUT_DIR/eval_norm.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval_norm.log
python train/evaluate.py --evals $EV --models $MODELS --out $OUTPUT_DIR/eval_shipped.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval_shipped.log
[ -s $OUTPUT_DIR/eval_shipped.json ] || exit 5
