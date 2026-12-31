#!/bin/bash
# GPU: the October third-party table (ar, fr, ko, tr; 1,000 documents at most) again, with full window coverage
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export HF_HOME=/tmp/hf
python pii/evaluate_pii.py --models Horizon-Labs/pii-redactor-small,Horizon-Labs/pii-redactor-base,openai/privacy-filter,gravitee-io/bert-small-pii-detection,OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1,iiiorg/piiranha-v1-detect-personal-information \
  --sets ar_pii_eval,fr_pii_bench,ko_kdpii,tr_kvkk --max_docs 1000 --save_preds --out $OUTPUT_DIR/pii_eval.json 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/eval.log
