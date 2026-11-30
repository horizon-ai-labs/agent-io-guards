#!/bin/bash
# GPU job: score released Horizon-Labs injection guards (as shipped on the Hub) + third-party detectors ONCE on the claim set
# (headline subset of public and sealed halves, .gated/claim_eval). train/evaluate.py, release normalizer prepended.
set -eo pipefail
cd $WORKSPACE; source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs
python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 4)' || { echo "no CUDA on $(hostname)"; exit 4; }
G=$WORKSPACE/.gated
M=Horizon-Labs/prompt-injection-guard-small,Horizon-Labs/prompt-injection-guard-base,Horizon-Labs/prompt-injection-guard-large,protectai/deberta-v3-base-prompt-injection-v2,deepset/deberta-v3-base-injection,leolee99/PIGuard,$G/Llama-Prompt-Guard-2-86M,$G/Llama-Prompt-Guard-2-22M,patronus-studio/wolf-defender-prompt-injection,NeuralTrust/prompt-guard-oss-small
python train/evaluate.py --normalize --evals $G/claim_eval --models $M --out $OUTPUT_DIR/eval_results.json 2>&1 | grep --line-buffered -v "it/s\]" | tee $OUTPUT_DIR/logs/eval.log
[ -s $OUTPUT_DIR/eval_results.json ] || exit 5
