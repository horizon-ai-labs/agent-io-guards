#!/bin/bash
# GPU job: finalise + freeze the injection claim set. ITEMS = generation output items.parquet.
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs; source scripts/env.sh
python3 -c "import torch; torch.zeros(1).cuda()" || { echo "GPU unusable on $(hostname)"; exit 4; }
G=$WORKSPACE/.gated/inj
python3 claim/finalize_claim.py $ITEMS $OUTPUT_DIR $G/v2_trainval_soft.parquet $G/v22/train.parquet $G/v22/val.parquet $G/v27/train.parquet \
  $G/v27/val.parquet $G/v29/train.parquet $G/v29/val.parquet 2>&1 | grep -v Warn | tee $OUTPUT_DIR/logs/finalize.log
[ -s $OUTPUT_DIR/manifest.json ] || exit 5
