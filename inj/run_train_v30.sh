#!/bin/bash
# NGPU GPUs, the runs shared out among those of our GPUs that work (GPU_ANY): NGPU=4 DATA=<dir with train/val.parquet and eval/> RUNS="small:0 base:0 small:0:0.4" [MAX_LEN=2048] bash inj/run_train_v30.sh
# -> $OUTPUT_DIR/<size>_<seed>[_<share>]/{model,eval_results.json,logs}; recipe of v2.7 / v2.3 (small lr 5e-5, base lr 3e-5, 2 epochs, distill 0.5); a third field keeps only that share of the twin rows
export GPU_ANY=1; source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1
ROOT=$OUTPUT_DIR; export V2=$(dirname $ROOT)/65d4f827-c645-4a38-bf33-8d5ea76adb08/v2; IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"; read -ra Q <<< "$RUNS"; PIDS=(); EVALS=${EVALS:-$DATA/eval}   # the registered twin evals are those of db279a49
for s in $(for r in "${Q[@]}"; do IFS=: read -r _ _ h <<< "$r"; [ -n "$h" ] && echo $h; done | sort -u); do mkdir -p $ROOT/data_$s; cp $DATA/val.parquet $ROOT/data_$s/
  python -c "
import pandas as pd, sys
t = pd.read_parquet('$DATA/train.parquet'); w = t.source.str.contains('web_twin/') & ~t.source.str.endswith('_clean'); x = pd.concat([t[~w], t[w].groupby('source').sample(frac=$s, random_state=0)]).sample(frac=1, random_state=0); x.to_parquet('$ROOT/data_$s/train.parquet'); print(len(t), '->', len(x))"; done
worker() {   # $1 = index of the GPU; takes every n-th run
  local rc=0 k z s h LR N D
  for ((k = $1; k < ${#Q[@]}; k += ${#G[@]})); do
    IFS=: read -r z s h <<< "${Q[$k]}"; N=${z}_$s${h:+_$h}; [ $z = base ] && LR=3e-5 || LR=5e-5; D=$DATA; [ -n "$h" ] && D=$ROOT/data_$h; echo "$N on ${G[$1]}"
    CUDA_VISIBLE_DEVICES=${G[$1]} OUTPUT_DIR=$ROOT/$N BASE=jhu-clsp/mmBERT-$z DATA=$D EXTRA="--lr $LR --epochs 2 --distill 0.5 --max_len ${MAX_LEN:-1024} --tokens_per_batch 65536 --seed $s" \
      EXTRA_EVALS=$WORKSPACE/.gated/eval_tool,$EVALS bash train/run_train_distill.sh > $ROOT/logs/$N.log 2>&1 || rc=1
  done
  return $rc
}
for ((i = 0; i < ${#G[@]}; i++)); do worker $i & PIDS+=($!); done
rc=0; for p in ${PIDS[@]}; do wait $p || rc=1; done; exit $rc
