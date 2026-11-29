"""Train/eval overlap audit for all other released Horizon-Labs models (follow-up to inj/contam_audit.py, operator review 2026-11-29).
Input: .tmp/audit_map.json (repo -> train files, eval files, text columns; built from COMPANY_STATE + train logs). For every model and
eval file: rows, exact duplicates within the file, and items whose nearest training example (embedding candidates, intfloat/
multilingual-e5-small; confirmed by char-5-gram Jaccard of normalised text) has Jaccard >= 0.5 (overlap) / >= 0.8 (near-verbatim).
Pair tasks are compared on the joined text; reranker / embedding models on queries only. Models with identical training files share
one embedding pass. python inj/contam_audit_all.py MAP.json OUT_DIR"""
import glob, hashlib, json, os, re, sys, unicodedata
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

mp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()
grams = lambda s: {s[i:i + 5] for i in range(max(1, len(s) - 4))}
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"); mdl = AutoModel.from_pretrained("intfloat/multilingual-e5-small").cuda().half().eval()


@torch.no_grad()
def embed(texts, bs=512):
    order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), 384), dtype=np.float16)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]; enc = tok(["query: " + texts[i][:1500] for i in idx], truncation=True, max_length=192, padding=True, return_tensors="pt").to("cuda")
        h = mdl(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1)
        E[idx] = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1).half().cpu().numpy()
    return E


def nn(Q, K):
    Kt = torch.from_numpy(K).cuda(); arg = np.zeros(len(Q), dtype=np.int64)
    for s in range(0, len(Q), 2048):
        arg[s:s + 2048] = (torch.from_numpy(Q[s:s + 2048]).cuda() @ Kt.T).max(1).indices.cpu().numpy()
    return arg


def load(path, cols, queries_only):
    if path.endswith(".json"):
        j = json.load(open(path)); items = j.get("items", j) if isinstance(j, dict) else j
        return [x.get("text") or f"{x.get('premise', '')} || {x.get('hypothesis', '')}" for x in items if isinstance(x, dict)]
    d = pd.read_parquet(path)
    if queries_only and "query" in d:
        return d["query"].astype(str).tolist()
    have = [c for c in (cols or []) if c in d.columns and d[c].dtype == object]
    if not have:
        have = [c for c in ("text", "sentence", "query", "premise") if c in d.columns][:1]
    return (d[have].astype(str).agg(" || ".join, axis=1) if len(have) > 1 else d[have[0]].astype(str)).tolist()


W, O = os.environ.get("WORKSPACE", "/workspace"), os.path.dirname(os.environ.get("OUTPUT_DIR", "/outputs/x"))
fix = lambda p: p.replace("/workspace/", W.rstrip("/") + "/", 1) if p.startswith("/workspace/") else (p.replace("/outputs/", O.rstrip("/") + "/", 1) if p.startswith("/outputs/") else p)
M = json.load(open(mp)); cache, rows = {}, []
for m in M:   # map paths are container paths (/workspace, /outputs); jobs see cluster paths
    for k in ("train_files", "eval_files", "val_files"):
        if m.get(k):
            m[k] = [fix(p) for p in m[k]]
for m in M:
    repo = m["repo"].split("/")[1]; tf = sorted(m.get("train_files") or []); ef = m.get("eval_files") or []
    if not tf or not ef:
        print("skip", repo, flush=True); continue
    qo = any(k in repo for k in ("reranker", "embedding"))
    key = hashlib.md5(json.dumps([tf, m.get("text_columns"), qo]).encode()).hexdigest()
    if key not in cache:
        tr = []
        for p in tf:
            try:
                tr += load(p, m.get("text_columns"), qo)
            except Exception as e:
                print("train load fail", p, e, flush=True)
        tr = list(dict.fromkeys(t for t in tr if t and t.strip()))
        cache[key] = (tr, [norm(t) for t in tr], embed(tr)); print("train", repo, len(tr), flush=True)
    tr, trn, K = cache[key]; items = []
    for p in ef:
        try:
            ev = load(p, m.get("eval_text_columns"), qo)
        except Exception as e:
            print("eval load fail", p, e, flush=True); continue
        if not ev:
            continue
        evn = [norm(t) for t in ev]; a = nn(embed(ev), K)
        j = np.array([len(grams(x) & grams(trn[i])) / max(1, len(grams(x) | grams(trn[i]))) for x, i in zip(evn, a)])
        name = os.path.basename(p).rsplit(".", 1)[0]
        rows.append(dict(model=repo, eval=name, n=len(ev), exact_dup_within=int(pd.Series(evn).duplicated().sum()),
                         overlap_j50=int((j >= .5).sum()), overlap_j80=int((j >= .8).sum()), share_j50=round(float((j >= .5).mean()), 4)))
        items.append(pd.DataFrame(dict(eval=name, text=ev, jacc=j.round(3), nn=[tr[i][:200] for i in a])))
        print(json.dumps(rows[-1]), flush=True)
    if items:
        pd.concat(items, ignore_index=True).to_parquet(f"{out}/items_{repo}.parquet", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/summary.csv", index=False)
