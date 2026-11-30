#!/bin/bash
# GPU job: finalise + freeze the reranker claim set. RAW = generation raw.parquet.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs; source scripts/env.sh
python3 -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
G=$WORKSPACE/.gated/rr
python3 claim/finalize_rr_claim.py $RAW $OUTPUT_DIR $G/sub_v0.parquet,$G/sub_v1.parquet,$G/sub_v2.parquet,$G/mined.parquet,$G/miracl_q.parquet,$G/webfaq/mined.parquet \
  $G/passages_v12.parquet 2>&1 | grep -v Warn | tee $OUTPUT_DIR/logs/finalize.log
[ -s $OUTPUT_DIR/manifest.json ] || exit 5
