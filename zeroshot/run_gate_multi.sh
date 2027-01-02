#!/bin/bash
# one GPU, ONCE per size: SIZE=small A=<dir of run_average.sh> B=<the other> bash zeroshot/run_gate_multi.sh -> $OUTPUT_DIR/gate.txt (pre-registered 2027-01-02, evals_multi_fresh)
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh; E=zeroshot/evals_multi_fresh; clean() { grep --line-buffered -vE "it/s\]|Warning"; }
T=/tmp/gatem_$$; trap 'rm -rf $T' EXIT; pip install -q --target $T --no-deps gliner2==2.2.2 gliclass==0.1.22
cp $A/dev_template.json $OUTPUT_DIR/one_A.json; cp $B/dev_template.json $OUTPUT_DIR/one_B.json
python zeroshot/evaluate_multi.py --models $A/model,$B/model --evals $E --out $OUTPUT_DIR/runs.json 2>&1 | clean
python zeroshot/evaluate_multi.py --models Horizon-Labs/multilingual-zeroshot-$SIZE --evals $E --out $OUTPUT_DIR/nli.json 2>&1 | clean
PYTHONPATH=$T:$PYTHONPATH python zeroshot/evaluate_multi.py --models fastino/GLiNER2.5-multi-Decide,knowledgator/gliclass-multilang-mini --evals $E --out $OUTPUT_DIR/others.json 2>&1 | clean
python zeroshot/gate_multi.py $SIZE $OUTPUT_DIR | tee $OUTPUT_DIR/gate.txt
