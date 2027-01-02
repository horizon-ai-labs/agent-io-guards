#!/bin/bash
# one GPU, ONCE per size: SIZE=small RUNS=<model dir of average A>,<of average B> bash zeroshot/run_gate_single2.sh -> $OUTPUT_DIR/gate.txt (second attempt, pre-registered 2027-01-02 10:58, evals_fresh3)
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/speed; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
export NGPU=1; source scripts/gpu_ok.sh; source scripts/env.sh
T=/tmp/gate_$$; trap 'rm -rf $T' EXIT; pip install -q --target $T --no-deps gliner2==2.2.2 gliclass==0.1.22
E=zeroshot/evals_fresh3; NLI=Horizon-Labs/multilingual-zeroshot-$SIZE; cp zeroshot/evals/{banking77,massive}.json $OUTPUT_DIR/speed/;   # banking77 comes first and warms both up
clean() { grep --line-buffered -vE "it/s\]|Warning"; }
python zeroshot/evaluate_single.py --models ${RUNS%%,*} --evals $OUTPUT_DIR/speed --out $OUTPUT_DIR/speed_single.json 2>&1 | clean
python zeroshot/evaluate_zs.py --models $NLI --evals $OUTPUT_DIR/speed --out $OUTPUT_DIR/speed_nli.json 2>&1 | clean
python zeroshot/evaluate_single.py --models $RUNS --evals $E --out $OUTPUT_DIR/runs.json 2>&1 | clean
python zeroshot/evaluate_zs.py --models $NLI --evals $E --out $OUTPUT_DIR/nli.json 2>&1 | clean
PYTHONPATH=$T:$PYTHONPATH python zeroshot/evaluate_single.py --models fastino/GLiNER2.5-multi-Decide,knowledgator/gliclass-multilang-mini --evals $E --out $OUTPUT_DIR/others.json 2>&1 | clean
python zeroshot/gate_single2.py $SIZE $OUTPUT_DIR | tee $OUTPUT_DIR/gate.txt
