#!/bin/bash
# GPU job: score released Horizon-Labs rerankers (Hub, as shipped) + baselines ONCE on the reranker claim set (headline items, public and
# sealed halves). FIN = finalize job id. rerank/eval_rerank.py (nDCG@10 over the 10 candidates per query).
set -o pipefail
cd $WORKSPACE && source scripts/env.sh && mkdir -p $OUTPUT_DIR/logs
python -c "import torch; assert torch.cuda.is_available()" || { echo "GPU unusable on $(hostname)"; exit 4; }
F=$(ls -d $(dirname $OUTPUT_DIR)/$FIN*)
M=Horizon-Labs/multilingual-reranker-small,Horizon-Labs/multilingual-reranker-base,BAAI/bge-reranker-v2-m3,cross-encoder/mmarco-mMiniLMv2-L12-H384-v1,qwen3rr:Qwen/Qwen3-Reranker-0.6B
for sp in public sealed; do
  python rerank/eval_rerank.py --models $M --evals $F/${sp}_eval --out $OUTPUT_DIR/claim_rr_$sp.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log
done
[ -s $OUTPUT_DIR/claim_rr_sealed.json ] || exit 5
