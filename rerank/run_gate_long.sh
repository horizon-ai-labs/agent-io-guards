#!/bin/bash
# THE GATE of the long-document rerankers, once per size (COMPANY_STATE 2026-12-31): one GPU, REF=<released> RUNS=<seed 0 dir>,<seed 1 dir> [BASELINE=BAAI/bge-reranker-v2-m3] bash rerank/run_gate_long.sh
# MLDR test (mteb/MultiLongDocReranking, 13 languages, its own candidates) at 8,192 tokens and the short sets of rerank/evals at 512 -> $OUTPUT_DIR/{long,short}.json, gate.txt
set -eo pipefail
source scripts/env.sh; source scripts/gpu_ok.sh; mkdir -p $OUTPUT_DIR/logs; export PYTHONDONTWRITEBYTECODE=1 HF_HOME=${TMPDIR:-/tmp}/hf; T=${TMPDIR:-/tmp}/mldr_test; rm -rf $T; mkdir -p $T
python - $T <<'P'
import random, sys
import pandas as pd
from huggingface_hub import hf_hub_download
mt = lambda l, x: pd.read_parquet(hf_hub_download("mteb/MultiLongDocReranking", f"{l}-{x}/test-00000-of-00001.parquet", repo_type="dataset", revision="ad09ce14c17bce6edae151b7f6ef12e15d91dbf3"))
for l in "ar de en es fr hi it ja ko pt ru th zh".split():
    c, q, y, t = (mt(l, x) for x in ("corpus", "queries", "qrels", "top_ranked")); D, Q = dict(zip(c.id, c.text)), dict(zip(q.id, q.text)); Y = {(a, b): s for a, b, s in zip(y["query-id"], y["corpus-id"], y.score)}; rows = []
    for i, k in zip(t["query-id"], t["corpus-ids"]):
        k = sorted(k); random.Random(i).shuffle(k); rows.append((i, Q[i], [D[x] for x in k], [int(Y.get((i, x), 0)) for x in k]))
    r = pd.DataFrame(rows, columns=["qid", "query", "docs", "rels"]); assert r.rels.map(max).min() > 0; r.to_parquet(f"{sys.argv[1]}/mldr_{l}.parquet"); print(l, len(r), "queries, candidates", r.docs.map(len).min(), r.docs.map(len).max(), flush=True)
P
python rerank/eval_rerank.py --models $REF,$RUNS,${BASELINE:-BAAI/bge-reranker-v2-m3} --evals $T --out $OUTPUT_DIR/long.json --bs 16 --max_len 8192 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/long.log
python rerank/eval_rerank.py --models $REF,$RUNS --evals rerank/evals --out $OUTPUT_DIR/short.json --max_len 512 2>&1 | grep --line-buffered -vE "it/s\]|Warning" | tee $OUTPUT_DIR/logs/short.log
python - $OUTPUT_DIR $REF $RUNS <<'P' | tee $OUTPUT_DIR/gate.txt
import json, sys
import numpy as np
o, ref, runs = sys.argv[1], sys.argv[2], sys.argv[3].split(","); L, S = json.load(open(f"{o}/long.json")), json.load(open(f"{o}/short.json")); K = sorted(k for k in L[ref] if k.startswith("mldr_")); ok = True
m = lambda R, k: float(np.mean([R[r][k]["ndcg10"] if isinstance(R[r][k], dict) else R[r][k] for r in runs])); v = lambda R, r, k: R[r][k]["ndcg10"] if isinstance(R[r][k], dict) else R[r][k]
def say(name, x, bar, now): global ok; ok &= x >= bar; print(f"{name:14s} {x:.4f} >= {bar:.4f} (released {now:.4f}) {'PASS' if x >= bar else 'FAIL'}")
now = float(np.mean([v(L, ref, k) for k in K])); say("MLDR mean", float(np.mean([m(L, k) for k in K])), now + (.03 if "base" in ref else .01), now)
for k in K: say(k, m(L, k), v(L, ref, k) - .02, v(L, ref, k))
for k in ("_miracl", "_wiki", "_other"): say(k, m(S, k), v(S, ref, k) - .005, v(S, ref, k))
for r in L: print(r, "MLDR mean", round(float(np.mean([v(L, r, k) for k in K])), 4))
print("ALL PASS" if ok else "FAIL")
P
