"""Candidates for the long-document queries (one GPU).   python rerank/mine_long.py DOCS_DIR QDIR OUT_DIR [N_QUERIES]
One query per page (a question 70%, keywords 20%, an English question 10% where there is one) and 8 candidates of the same language: the source page; for 40% of the queries the source page without the passage
the query was written for; then in turn the nearest pages by their passage and by their first 512 tokens (BAAI/bge-m3), so most other pages are about the same subject.
-> OUT_DIR/mined.parquet {qid, pid, query, qtype, qlang, cands}, OUT_DIR/docs.parquet {pid, text, lang} (pid + 10,000,000 = the page without its passage)"""
import glob, random, sys
import pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
D, QD, OUT = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; rng = random.Random(0); CUT = 10_000_000
d = pd.read_parquet(f"{D}/docs.parquet").reset_index(drop=True); w = [t[a:b] for t, a, b in zip(d.text, d.a, d.b)]
q = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{QD}/*.jsonl"))], ignore_index=True); Q = []
for pid, g in q.groupby("pid"):
    by = dict(zip(g.qtype, g["query"])); k = rng.choices(["question", "keywords", "english"], [70, 20, 10])[0]; k = k if k in by else next(iter(by)); Q.append((pid, by[k], k))
q = pd.DataFrame(Q, columns=["pid", "query", "qtype"]).sample(frac=1, random_state=0).head(N).reset_index(drop=True); pos = {p: i for i, p in enumerate(d.pid)}; q["row"] = q.pid.map(pos); q["lang"] = d.lang.values[q.row]
tok = AutoTokenizer.from_pretrained("BAAI/bge-m3"); m = AutoModel.from_pretrained("BAAI/bge-m3", dtype=torch.float16).cuda().eval()


@torch.no_grad()
def emb(t, L, bs=256):
    out = torch.zeros(len(t), 1024, dtype=torch.float16); o = sorted(range(len(t)), key=lambda i: len(t[i]))
    for s in range(0, len(t), bs):
        b = o[s:s + bs]; e = tok([t[i][:6000] for i in b], truncation=True, max_length=L, padding=True, return_tensors="pt").to("cuda"); out[b] = torch.nn.functional.normalize(m(**e).last_hidden_state[:, 0].float(), dim=-1).half().cpu()
    return out.cuda()


W, S, E = emb(w, 512), emb(d.text.tolist(), 512), emb(q["query"].tolist(), 64); C, cut = [None] * len(q), set()
for lang, g in q.groupby("lang"):
    pool = torch.tensor((d.lang == lang).to_numpy().nonzero()[0]).cuda(); e = E[torch.tensor(g.index.values).cuda()]; near = [pool[(e @ X[pool].T).float().topk(min(12, len(pool)), 1).indices].cpu().tolist() for X in (W, S)]
    for k, (i, src) in enumerate(zip(g.index, g.row)):
        c = [int(d.pid[src])]
        if rng.random() < .4 and len(d.text[src]) - (d.b[src] - d.a[src]) > 800: c.append(c[0] + CUT); cut.add(src)
        for x in (x for z in zip(*(n[k] for n in near)) for x in z):
            if len(c) < 8 and int(d.pid[x]) not in c: c.append(int(d.pid[x]))
        C[i] = c
q["cands"] = C; q["qid"] = range(len(q)); q["qlang"] = ["eng_Latn" if t == "english" else l for t, l in zip(q.qtype, q.lang)]; q[["qid", "pid", "query", "qtype", "qlang", "lang", "cands"]].to_parquet(f"{OUT}/mined.parquet")
x = d.loc[sorted(cut)]; x = pd.DataFrame(dict(pid=x.pid + CUT, text=[(t[:a].rstrip() + "\n" + t[b:].lstrip()).strip() for t, a, b in zip(x.text, x.a, x.b)], lang=x.lang)); pd.concat([d[["pid", "text", "lang"]], x]).to_parquet(f"{OUT}/docs.parquet")
print("queries", len(q), q.qtype.value_counts().to_dict(), "pages", len(d), "+", len(x), "without the passage; candidates", q.cands.map(len).value_counts().to_dict())
