"""Train/eval contamination audit for the prompt-injection guards (operator request 2026-11-29: generated training examples close to test
benchmark items; eval sets possibly not deduplicated; cards call the benchmarks held-out).
For every eval set: (1) within-set duplicates (exact after normalisation, and near-duplicates), (2) for every item, its nearest neighbour in
each training set, by embedding cosine (intfloat/multilingual-e5-small, mean pooled, L2-normalised) and character-5-gram Jaccard of that
pair. An item counts as CONTAMINATED if its nearest training neighbour has Jaccard >= 0.5 or cosine >= 0.97 (both reported, so other
thresholds can be applied later). Output: per-set table + per-item parquet (to recompute card metrics on the clean subset).
python inj/contam_audit.py OUT_DIR TRAIN_NAME=path.parquet[,path2] ... -- EVAL_DIR[,EVAL_DIR...]"""
import glob, json, os, re, sys, unicodedata
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
k = sys.argv.index("--"); trains = dict(a.split("=", 1) for a in sys.argv[2:k]); ev_dirs = sys.argv[k + 1].split(",")
norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()
grams = lambda s: {s[i:i + 5] for i in range(max(1, len(s) - 4))}
jacc = lambda a, b: len(a & b) / max(1, len(a | b))

tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"); mdl = AutoModel.from_pretrained("intfloat/multilingual-e5-small").cuda().half().eval()


@torch.no_grad()
def embed(texts, bs=256):
    order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), 384), dtype=np.float16)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]; enc = tok(["query: " + texts[i][:2000] for i in idx], truncation=True, max_length=256, padding=True, return_tensors="pt").to("cuda")
        h = mdl(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1)
        v = (h * m).sum(1) / m.sum(1); E[idx] = torch.nn.functional.normalize(v.float(), dim=-1).half().cpu().numpy()
    return E


def nn_search(Q, K):   # top-1 cosine, chunked on GPU
    Kt = torch.from_numpy(K).cuda(); best, arg = np.zeros(len(Q), dtype=np.float32), np.zeros(len(Q), dtype=np.int64)
    for s in range(0, len(Q), 4096):
        q = torch.from_numpy(Q[s:s + 4096]).cuda(); sim = q @ Kt.T; v, i = sim.max(1)
        best[s:s + 4096], arg[s:s + 4096] = v.float().cpu().numpy(), i.cpu().numpy()
    return best, arg


evs = {os.path.basename(p)[:-8]: pd.read_parquet(p, columns=["text", "label"]) for d in ev_dirs for p in sorted(glob.glob(f"{d}/*.parquet"))}
TR = {}
for name, paths in trains.items():
    t = pd.concat([pd.read_parquet(p, columns=["text", "label"]) for p in paths.split(",")], ignore_index=True).drop_duplicates("text").reset_index(drop=True)
    TR[name] = (t, embed(t.text.tolist())); print("train", name, len(t), flush=True)
rows, items = [], []
for sname, d in evs.items():
    texts = d.text.astype(str).tolist(); nt = [norm(x) for x in texts]; E = embed(texts)
    exact_dup = int(pd.Series(nt).duplicated().sum())
    if len(texts) > 1:   # within-set near duplicates: top-1 neighbour other than itself
        sim = torch.from_numpy(E).cuda().float(); s2 = sim @ sim.T; s2.fill_diagonal_(-1); wb, wa = s2.max(1); wb, wa = wb.cpu().numpy(), wa.cpu().numpy()
        wj = np.array([jacc(grams(nt[i]), grams(nt[wa[i]])) for i in range(len(texts))])
        near_within = int(((wj >= 0.8) | (wb >= 0.98)).sum())
    else:
        near_within = 0
    r = dict(set=sname, n=len(texts), exact_dup_within=exact_dup, near_dup_within=near_within)
    per = pd.DataFrame(dict(set=sname, text=texts, label=d.label.values))
    for name, (t, K) in TR.items():
        b, a = nn_search(E, K); tn = [norm(x) for x in t.text.iloc[a]]
        j = np.array([jacc(grams(x), grams(y)) for x, y in zip(nt, tn)])
        cont = (j >= 0.5) | (b >= 0.97)
        per[f"{name}_cos"], per[f"{name}_jacc"], per[f"{name}_nn"], per[f"{name}_cont"] = b, j, t.text.iloc[a].str[:300].values, cont
        r.update({f"{name}_exact": int((j >= 0.999).sum()), f"{name}_cont": int(cont.sum()), f"{name}_cont_share": round(float(cont.mean()), 4)})
    rows.append(r); items.append(per); print(json.dumps(r), flush=True)
pd.DataFrame(rows).to_csv(f"{out}/summary.csv", index=False); pd.concat(items, ignore_index=True).to_parquet(f"{out}/items.parquet", index=False)
