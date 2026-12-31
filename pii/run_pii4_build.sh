#!/bin/bash
# PII v2 data: JOBS="dir dir" [V0_N=150000 BUILD="--short 70000 --org_ignore"] bash pii/run_pii4_build.sh -> $OUTPUT_DIR/data/{train,val}.parquet, near-duplicates of any dev / test item removed (one GPU)
set -eo pipefail
source scripts/env.sh; mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/ev; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf
source scripts/gpu_ok.sh
O=$(dirname $OUTPUT_DIR); V0=$O/9c9aad98-187c-4c31-99c9-e94b066242c5/pii_v0
python pii/build_pii_v4.py $OUTPUT_DIR/data $JOBS --v0 $V0 --v0_n ${V0_N:-150000} $BUILD 2>&1 | tee $OUTPUT_DIR/logs/build.log
SETS=redactionbench,privacy_bench,tab_echr,ru_pii_benchmark,ar_pii_eval,fr_pii_bench,ko_kdpii,tr_kvkk,de_syntriq,es_galerna
python pii/evaluate_pii.py --dump $OUTPUT_DIR/ev --sets $SETS --max_docs 100000 2>&1 | grep bench | tee -a $OUTPUT_DIR/logs/build.log
python - <<'P'
import glob, json, os
o = os.environ["OUTPUT_DIR"]; R = [dict(text=t[i:i + 2000]) for p in glob.glob(o + "/ev/*.jsonl") for l in open(p) for t in [json.loads(l)["text"]] for i in range(0, len(t), 2000)]
json.dump(R, open(o + "/ev/all.json", "w")); print("eval pieces", len(R))
P
python scripts/decontam.py --train $OUTPUT_DIR/data/train.parquet --eval $OUTPUT_DIR/ev/all.json --out $OUTPUT_DIR/data/clean.parquet --report $OUTPUT_DIR/logs/decontam.json 2>&1 | tail -n 8 | tee -a $OUTPUT_DIR/logs/build.log
mv $OUTPUT_DIR/data/clean.parquet $OUTPUT_DIR/data/train.parquet; rm -r $OUTPUT_DIR/ev
