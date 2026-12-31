#!/bin/bash
# usage: bash ner/labels.sh OUT.jsonl [MIN_WEIGHT] : merges every teacher label file so far (needs jobs' outputs; ids in COMPANY_STATE.md, product 12b)
O=${O:-/outputs}; Q=$(ls $O/{69966829,07c3e4b4,9fc9b0f9,b8eefec2,b767ae54,1e2e9ba5,5d91c792,743ce937,3efb057c}-*/votes_*.jsonl)
python3 - "$O" > .tmp/v12.jsonl <<'P'
# shards of sel_v12.parquet carry pids from 200,000,000 on; nothing to rename, only skip partial last lines
import glob, sys
for j in open("ner/v12_jobs.txt").read().split():
    for f in glob.glob(f"{sys.argv[1]}/{j}-*/votes_*.jsonl"):
        for l in open(f):
            if l.endswith("}\n"): sys.stdout.write(l)
P
A=(); for f in $O/{9bd8cdc7,eb6fa9b9,64756264,72b48924}-*/*@low.jsonl; do A+=("1=$f"); done
.venv/bin/python ner/combine_labels.py .gated/ner2/sel_big.parquet "$1" "${2:-1}" $Q .tmp/v12.jsonl "${A[@]}"; rm .tmp/v12.jsonl
