"""Pre-training decontamination (policy from ticket 20261129-181103): drop every training row that is a near-duplicate of ANY evaluation
item. Same similarity as the audits (inj/contam_audit.py, inj/contam_audit_all.py): candidates by multilingual-e5-small cosine (top-k
eval neighbours per training row), confirmed by char-5-gram Jaccard of normalised text; a row is dropped when max Jaccard >= --thr (0.5),
or when its normalised text equals an eval item exactly. Direction is train -> eval, so every overlapping training row is caught, not only
each eval item's single nearest neighbour.
python scripts/decontam.py --train T.parquet [--text-col text] --eval E1.parquet E2.json ... [--eval-col text] --out T_clean.parquet
       [--report R.json] [--thr 0.5] [--k 5]
Eval files: parquet (column --eval-col, else text/sentence/query/premise) or json (list of dicts or {"items": [...]}, key "text").
Writes the clean parquet, the dropped rows (OUT with .dropped.parquet: text, jacc, eval_file, eval_text) and a JSON report.
Runs on CPU for small sets; use a GPU job for >100k rows."""
import argparse, json, os, re, unicodedata
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()
grams = lambda s: {s[i:i + 5] for i in range(max(1, len(s) - 4))}


def jacc(a, b):
    ga, gb = grams(a), grams(b)
    return len(ga & gb) / max(1, len(ga | gb))


def load_eval(path, col):
    if path.endswith(".json"):
        j = json.load(open(path)); items = j.get("items", j) if isinstance(j, dict) else j
        return [str(x.get("text")) for x in items if isinstance(x, dict) and x.get("text")]
    d = pd.read_parquet(path); c = col if col in d.columns else next(c for c in ("text", "sentence", "query", "premise") if c in d.columns)
    return d[c].dropna().astype(str).tolist()


class Embedder:
    def __init__(self):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
        self.mdl = AutoModel.from_pretrained("intfloat/multilingual-e5-small").to(self.dev).eval()
        if self.dev == "cuda":
            self.mdl = self.mdl.half()

    @torch.no_grad()
    def __call__(self, texts, bs=512):
        order = np.argsort([len(t) for t in texts]); E = torch.zeros((len(texts), 384), dtype=torch.float16)
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            enc = self.tok(["query: " + texts[i][:1500] for i in idx], truncation=True, max_length=192, padding=True, return_tensors="pt").to(self.dev)
            h = self.mdl(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1)
            E[idx] = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1).half().cpu()
        return E


def decontaminate(train, evals, thr=.5, k=5, emb=None):
    """train: list of str; evals: {file: [str]}. Returns (keep mask, jacc per row, eval file per row, eval text per row)."""
    ev_text, ev_file = [], []
    for f, xs in evals.items():
        ev_text += xs; ev_file += [f] * len(xs)
    evn = [norm(t) for t in ev_text]; exact = {t: i for i, t in enumerate(evn)}
    trn = [norm(t) for t in train]; emb = emb or Embedder(); dev = emb.dev
    K = emb(ev_text).to(dev); Q = emb(train); k = min(k, len(ev_text))
    J, A = np.zeros(len(train)), np.zeros(len(train), dtype=np.int64)
    for s in range(0, len(train), 2048):
        q = Q[s:s + 2048].to(dev); top = (q.float() @ K.float().T if dev == "cpu" else q @ K.T).topk(k, dim=1).indices.cpu().numpy()
        for r, cand in enumerate(top):
            i = s + r
            if trn[i] in exact:
                J[i], A[i] = 1.0, exact[trn[i]]; continue
            js = [jacc(trn[i], evn[c]) for c in cand]; b = int(np.argmax(js)); J[i], A[i] = js[b], cand[b]
    return J < thr, J, [ev_file[a] for a in A], [ev_text[a] for a in A]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--text-col", default="text"); ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--eval-col", default="text"); ap.add_argument("--out", required=True); ap.add_argument("--report")
    ap.add_argument("--thr", type=float, default=.5); ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    d = pd.read_parquet(a.train); evals = {os.path.basename(p): load_eval(p, a.eval_col) for p in a.eval}
    keep, J, ef, et = decontaminate(d[a.text_col].astype(str).tolist(), evals, a.thr, a.k)
    d[keep].reset_index(drop=True).to_parquet(a.out, index=False)
    drop = pd.DataFrame(dict(text=d[a.text_col][~keep].values, jacc=J[~keep].round(3), eval_file=np.array(ef)[~keep], eval_text=np.array(et)[~keep]))
    drop.to_parquet(a.out.replace(".parquet", ".dropped.parquet"), index=False)
    rep = dict(train=a.train, rows=len(d), kept=int(keep.sum()), dropped=int((~keep).sum()), thr=a.thr, k=a.k,
               dropped_by_eval_file=drop.eval_file.value_counts().to_dict(), eval_rows={f: len(x) for f, x in evals.items()})
    print(json.dumps(rep, indent=1))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
