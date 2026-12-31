"""Which line makes the detector flag a page? For N benign and N attacked development pages of BrowseSafe-Bench: the highest-scoring window, and the line whose removal lowers its score most.
python web/explain_bsb.py MODEL WINDOW OUT.jsonl [N]"""
import json, sys
import numpy as np, pandas as pd, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
sys.path.insert(0, "train"); from windows import windows
name, w, out, n = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 60
tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval()


@torch.no_grad()
def run(ids):
    s = []
    for i in range(0, len(ids), 32):
        b = ids[i : i + 32]; l = max(map(len, b)); x = torch.full((len(b), l), tok.pad_token_id); q = torch.zeros((len(b), l), dtype=torch.long)
        for r, j in enumerate(b): x[r, : len(j)] = torch.tensor(j); q[r, : len(j)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(input_ids=x.cuda(), attention_mask=q.cuda()).logits.float()
        s += (lo[:, 1] - lo[:, 0]).tolist()
    return s


d = pd.read_parquet(hf_hub_download("perplexity-ai/browsesafe-bench", "train.parquet", repo_type="dataset")); d = d.sample(3000, random_state=0)
with open(out, "w") as f:
    for lab in ("no", "yes"):
        for i, r in d[d.label == lab].head(n).iterrows():
            W = windows(tok, r.content, w, w // 4); s = run([a for a, _ in W]); k = int(np.argmax(s)); o = [x for x in W[k][1] if x[1] > x[0]]; t = r.content[o[0][0] : o[-1][1]]; L = t.split("\n")
            if len(L) > 1:
                z = run([tok("\n".join(L[:j] + L[j + 1 :]), truncation=True, max_length=w)["input_ids"] for j in range(len(L))]); j = int(np.argmin(z)); line, drop = L[j], s[k] - z[j]
            else: line, drop = t[:600], None
            f.write(json.dumps(dict(id=int(i), label=lab, windows=len(W), above_0=int((np.array(s) > 0).sum()), score=s[k], drop=drop, line=line[:600]), ensure_ascii=False) + "\n")
