#!/bin/bash
# GPU: re-run the published PII comparison with full window coverage; our models also with the RoPE settings 4.x used; pilots (PILOTS) on the dev sets.
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export HF_HOME=/tmp/hf; O=$(dirname $OUTPUT_DIR)
run() { python pii/evaluate_pii.py "$@" 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee -a $OUTPUT_DIR/logs/eval.log; }
for s in small base; do python scripts/rope4x_copy.py Horizon-Labs/pii-redactor-$s /tmp/rope4x/pii-$s; done
run --models $PILOTS --sets redactionbench,privacy_bench,tab_echr,ru_pii_benchmark --save_preds --out $OUTPUT_DIR/pilots.json
run --models Horizon-Labs/pii-redactor-small,Horizon-Labs/pii-redactor-base,openai/privacy-filter,gravitee-io/bert-small-pii-detection,OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1,iiiorg/piiranha-v1-detect-personal-information,/tmp/rope4x/pii-small,/tmp/rope4x/pii-base \
  --sets redactionbench,privacy_bench,tab_echr,ru_pii_benchmark --save_preds --out $OUTPUT_DIR/pii_eval.json
run --models Horizon-Labs/pii-redactor-small,Horizon-Labs/pii-redactor-base,openai/privacy-filter,gravitee-io/bert-small-pii-detection,OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1,iiiorg/piiranha-v1-detect-personal-information \
  --sets ours_gretel,ours_nemotron,ours_openpii,ours_synthetic_payment,ours_synthetic_pii,ar_pii_eval,fr_pii_bench,ko_kdpii,tr_kvkk --ours_data $O/14f2f96b-3393-45fc-9c4d-969a54ad7768/evdata --out $OUTPUT_DIR/pii_eval2.json
