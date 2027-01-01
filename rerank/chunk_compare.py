"""Whole documents against splitting them into chunks and taking the best chunk, on rerank/evals_long (MLDR development split), and the time per document.
python rerank/chunk_compare.py --models A,B --evals rerank/evals_long --out R.json     (one GPU, bf16, sorted batches of 16 documents or 64 chunks)
Modes: cut512 = first 512 tokens; chunk512 = every non-overlapping chunk of the document that fits in 512 tokens with the query, maximum score; full = 8,192 tokens."""
import argparse, glob, json, math, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True); ap.add_argument("--pad_to", type=int, default=64)
args = ap.parse_args()
EV = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{args.evals}/*.parquet"))}


def ndcg10(rels, sc):
    d = lambda r: sum((2 ** x - 1) / math.log2(k + 2) for k, x in enumerate(r[:10])); ideal = d(sorted(rels, reverse=True))
    return d([rels[i] for i in np.argsort(-np.asarray(sc), kind="stable")]) / ideal if ideal else 0.0


@torch.no_grad()
def score(m, tok, seqs, bs):
    out = np.zeros(len(seqs)); order = np.argsort([len(s) for s in seqs])[::-1]
    for s in range(0, len(seqs), bs):
        b = order[s:s + bs]; L = math.ceil(max(len(seqs[i]) for i in b) / args.pad_to) * args.pad_to
        x = torch.full((len(b), L), tok.pad_token_id); a = torch.zeros((len(b), L), dtype=torch.long)
        for j, i in enumerate(b): x[j, :len(seqs[i])] = torch.tensor(seqs[i]); a[j, :len(seqs[i])] = 1
        out[b] = m(input_ids=x.cuda(), attention_mask=a.cuda()).logits.float()[:, 0].cpu().numpy()
    return out


res = {}
for spec in args.models.split(","):
    tok = AutoTokenizer.from_pretrained(spec); m = AutoModelForSequenceClassification.from_pretrained(spec, torch_dtype=torch.bfloat16).cuda().eval(); r = {}
    ids = lambda t: tok(t, add_special_tokens=False, truncation=False)["input_ids"]
    A, B = ids("one"), ids("two"); w = tok("one", "two")["input_ids"]; i = next(k for k in range(len(w)) if w[k:k + len(A)] == A); j = next(k for k in range(len(w) - 1, 0, -1) if w[k:k + len(B)] == B)
    pre, mid, suf = w[:i], w[i + len(A):j], w[j + len(B):]; n_sp = len(pre + mid + suf); pair = lambda q, d: pre + q + mid + d + suf
    probe = pair(ids("How tall is it?"), ids("It is 330 metres tall.")); assert probe == tok("How tall is it?", "It is 330 metres tall.")["input_ids"], "pair layout"
    for name, df in EV.items():
        Q = [ids(q) for q in df["query"]]; docs = [(i, ids(d)) for i, ds in enumerate(df.docs) for d in ds]; r[name] = dict(n_docs=len(docs), tokens=float(np.mean([len(d) for _, d in docs])))
        for mode in ("cut512", "chunk512", "full"):
            seqs, own = [], []
            for k, (i, d) in enumerate(docs):
                room = (8192 if mode == "full" else 512) - len(Q[i]) - n_sp; assert room > 0
                for s in (range(0, max(len(d), 1), room) if mode == "chunk512" else [0]): seqs.append(pair(Q[i], d[s:s + room])); own.append(k)
            torch.cuda.synchronize(); t0 = time.time(); sc = score(m, tok, seqs, 16 if mode == "full" else 64); dt = time.time() - t0
            best = np.full(len(docs), -np.inf); np.maximum.at(best, own, sc); k, nd = 0, []
            for rels in df.rels: nd.append(ndcg10(list(rels), best[k:k + len(rels)])); k += len(rels)
            r[name][mode] = dict(ndcg10=float(np.mean(nd)), ms_per_doc=1000 * dt / len(docs), passes=len(seqs))
    for mode in ("cut512", "chunk512", "full"):
        N = sum(v["n_docs"] for v in r.values() if "n_docs" in v); print(spec, mode, "nDCG@10", round(float(np.mean([v[mode]["ndcg10"] for v in r.values()])), 4), "ms/doc", round(sum(v[mode]["ms_per_doc"] * v["n_docs"] for v in r.values()) / N, 2), flush=True)
    res[spec] = r; json.dump(res, open(args.out, "w"), indent=1); del m; torch.cuda.empty_cache()
