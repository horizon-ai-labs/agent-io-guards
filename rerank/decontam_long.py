"""Clean the pages and queries of the long-document training set against the evaluation sets, before mining (CPU).   python rerank/decontam_long.py DOCS_DIR QDIR OUT_DIR
Pages: hashed 40-character windows of the normalised text (about 1 in 16 kept) are looked up among those of all MLDR documents (corpus of the test split and rerank/evals_long); a page goes when at least 5% of its windows are there.
Queries: against the MLDR queries (test and dev) and those of rerank/evals; a query goes when it is equal after normalisation or the character-5-gram Jaccard is at least 0.5, or when its page went.
-> OUT_DIR/docs.parquet, OUT_DIR/q/q.jsonl, OUT_DIR/decontam.json (counts only: nothing of the test split is printed)"""
import glob, json, os, re, sys, unicodedata
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer
D, QD, OUT = sys.argv[1:4]; os.makedirs(f"{OUT}/q", exist_ok=True); N, REV = 40, "ad09ce14c17bce6edae151b7f6ef12e15d91dbf3"; LANGS = "ar de en es fr hi it ja ko pt ru th zh".split()
norm = lambda s: re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()
P = 0x9E3779B97F4A7C15 | 1; INV = pow(P, -1, 2 ** 64); L = 200_000
with np.errstate(over="ignore"): PW = np.cumprod(np.r_[np.uint64(1), np.full(L, P, np.uint64)]); IP = np.cumprod(np.r_[np.uint64(1), np.full(L, INV, np.uint64)])


def windows(t):
    """sampled hashes of all windows of N characters: position independent (polynomial hash modulo 2^64)"""
    c = np.frombuffer(norm(t)[:L].encode("utf-32-le"), np.uint32).astype(np.uint64)
    if len(c) < N: return np.zeros(0, np.uint64)
    with np.errstate(over="ignore"): h = np.r_[np.uint64(0), np.cumsum(c * PW[: len(c)])]; h = (h[N:] - h[:-N]) * IP[: len(c) - N + 1]; h ^= h >> np.uint64(31); h *= np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(29)
    return np.unique(h[(h >> np.uint64(60)) == 0])


mt = lambda l, x: pd.read_parquet(hf_hub_download("mteb/MultiLongDocReranking", f"{l}-{x}/test-00000-of-00001.parquet", repo_type="dataset", revision=REV))
assert np.isin(windows("x yz " * 3 + "The quick brown fox jumps over the lazy dog, " * 40), windows("The quick brown fox jumps over the lazy dog. " * 50)).mean() > .5
E, EQ, nd = [], [], 0
for l in LANGS:
    x = pd.read_parquet(f"rerank/evals_long/mldr_{l}.parquet"); t = mt(l, "corpus").text.tolist() + [z for y in x.docs for z in y]; nd += len(t); E += [windows(z) for z in t]; EQ += mt(l, "queries").text.tolist() + x["query"].tolist()
for f in glob.glob("rerank/evals/*.parquet"): EQ += pd.read_parquet(f, columns=["query"])["query"].astype(str).tolist()
E = np.unique(np.concatenate(E)); EQ = sorted({norm(q) for q in EQ}); print("evaluation documents", nd, "windows", len(E), "queries", len(EQ), flush=True)
d = pd.read_parquet(f"{D}/docs.parquet").reset_index(drop=True); s = np.zeros(len(d))
for i, t in enumerate(d.text): w = windows(t); s[i] = (E[np.minimum(np.searchsorted(E, w), len(E) - 1)] == w).mean() if len(w) else 0
bad = s >= .05; q = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{QD}/*.jsonl"))], ignore_index=True).drop_duplicates(["pid", "qtype"]); n0 = len(q); print("pages", len(d), "dropped", int(bad.sum()), flush=True)
v = CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True, lowercase=False, dtype=np.float32); e = v.fit_transform(EQ); qn = [norm(x) for x in q["query"]]; m = v.transform(qn).tocsr(); ne = np.asarray(e.sum(1)).ravel(); nq = np.array([len({x[i:i + 5] for i in range(max(1, len(x) - 4))}) for x in qn]); J = np.zeros(len(q))
for a in range(0, len(q), 2000):
    z = (m[a:a + 2000] @ e.T).tocoo(); np.maximum.at(J, a + z.row, z.data / (nq[a + z.row] + ne[z.col] - z.data))
dup = (J >= .5) | np.isin(qn, EQ); keep = set(d.pid[~bad]); q2 = q[~dup & q.pid.isin(keep).to_numpy()]
d[~bad].to_parquet(f"{OUT}/docs.parquet"); q2.to_json(f"{OUT}/q/q.jsonl", orient="records", lines=True, force_ascii=False)
r = dict(pages=len(d), pages_dropped=int(bad.sum()), pages_dropped_by_lang=d.lang[bad].value_counts().to_dict(), queries=n0, queries_dropped_near_duplicate=int(dup.sum()), queries_left=len(q2), share_over_0=float((s > 0).mean())); json.dump(r, open(f"{OUT}/decontam.json", "w"), indent=1); print(json.dumps(r))
