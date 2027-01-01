#!/bin/bash
# Injection guard v3.1: fine-tune the released guard on the v3.0 data, then interpolate back towards it (w = (1-a) released + a new).
# NGPU GPUs, one run per GPU: RUNS="<size>:<seed>:<lr> ..." DATA=<data_0.4 of v3.0> ALPHAS="0.3 0.5 0.7 1" [DEV=<dir with old_val and held-out twins>] bash inj/run_v31.sh
# -> $OUTPUT_DIR/<size>_s<seed>_<lr>/{model,a<alpha>/model}; with DEV also dev.json, preds/ and bsb.json (BrowseSafe-Bench train-split sample) in there. Development sets only.
mkdir -p $OUTPUT_DIR/logs; exec > >(tee $OUTPUT_DIR/logs/main.log) 2>&1; set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; export PYTHONDONTWRITEBYTECODE=1; ALPHAS=${ALPHAS:-0.3 0.5 0.7 1}
read -ra Q <<< "$RUNS"; G=(${ALLOC//,/ }); [ ${#Q[@]} -le ${#G[@]} ] || { echo "more runs than GPUs"; exit 3; }
one() {
  set -eo pipefail; local z s lr d ref M a; IFS=: read -r z s lr <<< "$1"; export CUDA_VISIBLE_DEVICES=$2; d=$OUTPUT_DIR/${z}_s${s}_$lr; ref=Horizon-Labs/prompt-injection-guard-$z; M=$ref
  python train/train.py --base $ref --data $DATA --out $d/model --lr $lr --epochs 1 --distill 0.5 --max_len 2048 --tokens_per_batch 65536 --seed $s
  for a in $ALPHAS; do python zeroshot/interpolate.py $ref $d/model $a $d/a$a/model; M=$M,$d/a$a/model; done
  [ -z "$DEV" ] && return 0
  python train/evaluate.py --normalize --evals $DEV --models $M --out $d/dev.json; python web/eval_bsb.py --out $d/bsb.json --models $M --splits train
}
P=(); for i in ${!Q[@]}; do one ${Q[$i]} ${G[$i]} 2>&1 | grep --line-buffered -v "it/s\]" > $OUTPUT_DIR/logs/run$i.log & P+=($!); done
rc=0; for p in ${P[@]}; do wait $p || rc=1; done; tail -qn 3 $OUTPUT_DIR/logs/run*.log; exit $rc
