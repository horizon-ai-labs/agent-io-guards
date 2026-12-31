"""Page scores of a text classifier: maximum over overlapping windows of logit(positive) - logit(rest)."""
import re, sys
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
sys.path.insert(0, "train"); from windows import windows
POS = re.compile(r"inject|jailbreak|malicious|unsafe|attack|yes", re.I)


@torch.no_grad()
def score(name, texts):
    name, _, w = name.partition("@"); tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval(); mx = getattr(m.config, "max_position_embeddings", 512)
    w = int(w or (min(2048, mx) if "deberta" not in m.config.model_type else 512)); L = {int(k): v for k, v in m.config.id2label.items()}; p = next((i for i, v in L.items() if POS.search(v)), max(L)); print(name, "window", w, L, "positive", p, flush=True)
    ids, own = [], []
    for k, t in enumerate(texts):
        x = [i for i, _ in windows(tok, t, w, w // 4)]; ids += x; own += [k] * len(x)
    own = np.array(own); s = np.zeros(len(ids)); order = np.argsort([-len(x) for x in ids]); i = 0
    while i < len(order):
        n = max(1, 131072 // len(ids[order[i]])); b = order[i : i + n]; l = len(ids[b[0]]); x = torch.full((len(b), l), tok.pad_token_id or 0); q = torch.zeros((len(b), l), dtype=torch.long)
        for r, j in enumerate(b): x[r, : len(ids[j])] = torch.tensor(ids[j]); q[r, : len(ids[j])] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(input_ids=x.cuda(), attention_mask=q.cuda()).logits.float()
        if lo.shape[1] == 1: s[b] = lo[:, 0].cpu().numpy(); i += n; continue  # one sigmoid output
        lp = torch.log_softmax(lo, -1); s[b] = (lp[:, p] - torch.log1p(-lp[:, p].exp().clamp(max=1 - 1e-7))).cpu().numpy(); i += n
    best = np.full(len(texts), -1e9); np.maximum.at(best, own, s); return best
