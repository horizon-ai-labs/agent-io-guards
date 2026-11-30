"""Finalise + freeze the reranker claim set (claim/gen_rr_claim.py output). GPU job (embeddings for the overlap check).
1. Filters: generated items only; exact duplicate queries dropped.
2. Overlap with OUR reranker training data (scripts/decontam.py method, J >= 0.5): the query vs all training queries (mined synthetic
   queries, MIRACL train, WebFAQ), and every passage vs the training passage pool (passages_v12). An item is flagged (overlap_train) if its
   query or any of its graded-2 passages overlaps. Headline = judge_agrees & ~overlap_train.
3. Writes per split: {split}.parquet (all columns) and {split}_eval/claim_rr_{split}.parquet in rerank/evals format (qid, query, docs, rels;
   headline items only) + manifest.json with sha256 of every file.
python claim/finalize_rr_claim.py RAW.parquet OUT_DIR TRAIN_QUERIES.parquet[,more] TRAIN_PASSAGES.parquet"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from decontam import decontaminate, norm

raw, out, tq, tp = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
d = pd.read_parquet(raw); log = {"generated": len(d)}
d = d[d["query"].notna()].copy(); log["ok"] = len(d)
d["_n"] = d["query"].map(norm); log["dup_queries_dropped"] = int(d._n.duplicated().sum()); d = d[~d._n.duplicated()].drop(columns="_n").reset_index(drop=True)
TQ = pd.concat([pd.read_parquet(f, columns=["query"]) for f in tq.split(",")])["query"].dropna().astype(str).drop_duplicates().tolist()
TP = pd.read_parquet(tp, columns=["text"]).text.dropna().astype(str).drop_duplicates().tolist()
log["train_queries"], log["train_passages"] = len(TQ), len(TP)
kq, Jq, _, nq = decontaminate(d["query"].tolist(), {"train_queries": TQ}, thr=.5, k=5)
flat = [(i, doc) for i, r in d.iterrows() for doc, rel in zip(r.docs, r.rels) if rel == 2]
kp, Jp, _, _ = decontaminate([x for _, x in flat], {"train_passages": TP}, thr=.5, k=5)
pmax = pd.Series(Jp).groupby([i for i, _ in flat]).max()
d["query_train_jacc"] = Jq.round(3); d["passage_train_jacc"] = d.index.map(pmax).fillna(0).round(3)
d["overlap_train"] = (d.query_train_jacc >= .5) | (d.passage_train_jacc >= .5)
d["judge_agrees"] = d.judge_agrees.astype(bool); d["headline"] = d.judge_agrees & ~d.overlap_train
man = dict(log, final=len(d), overlap_train=int(d.overlap_train.sum()), judge_disagree=int((~d.judge_agrees).sum()), headline=int(d.headline.sum()))
for sp in ("public", "sealed"):
    x = d[d.split == sp].reset_index(drop=True); f = f"{out}/{sp}.parquet"; x.to_parquet(f, index=False)
    os.makedirs(f"{out}/{sp}_eval", exist_ok=True); e = f"{out}/{sp}_eval/claim_rr_{sp}.parquet"
    x[x.headline][["qid", "query", "docs", "rels"]].to_parquet(e, index=False)
    man[sp] = dict(items=len(x), headline=int(x.headline.sum()), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                   eval_sha256=hashlib.sha256(open(e, "rb").read()).hexdigest(), by_lang=x[x.headline].groupby("lang").size().to_dict())
json.dump(man, open(f"{out}/manifest.json", "w"), indent=1); print(json.dumps(man, indent=1))
