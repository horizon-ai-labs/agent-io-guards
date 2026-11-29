"""Prompt task & complexity classifier: card metrics on the full held-out test set vs its overlap-free subset (contamination audit
2026-11-29: 584/4,200 test prompts have a near-duplicate in the training data, char-5-gram Jaccard >= 0.5; WildChat users repeat prompts
and the pool was deduplicated by exact match only before the split). python prompt/eval_clean.py OUT.json AUDIT_ITEMS.parquet MODEL_DIR [...]"""
import json, os, sys
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import metrics

out, items, models = sys.argv[1], sys.argv[2], sys.argv[3:]
ref = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals", "test_judged.parquet"))
a = pd.read_parquet(items).drop_duplicates("text").set_index("text").jacc
ref["jacc"] = ref.text.map(a).fillna(0.0); clean = ref.jacc.values < .5; res = {"n": len(ref), "n_clean": int(clean.sum())}
for spec in models:
    tok = AutoTokenizer.from_pretrained(spec); m = AutoModelForSequenceClassification.from_pretrained(spec, torch_dtype=torch.bfloat16).cuda().eval()
    labels = [m.config.id2label[i] for i in range(m.config.num_labels)]; P = np.zeros((len(ref), len(labels))); order = np.argsort(ref.text.str.len().values)
    with torch.no_grad():
        for s in range(0, len(ref), 64):
            b = order[s:s + 64]; e = tok(ref.text.iloc[b].tolist(), truncation=True, max_length=512, padding=True, return_tensors="pt")
            P[b] = torch.sigmoid(m(input_ids=e["input_ids"].cuda(), attention_mask=e["attention_mask"].cuda()).logits.float()).cpu().numpy()
    pred = pd.DataFrame(P, columns=labels)
    full = metrics(pred, ref, ref.lang.values); cl = metrics(pred[clean].reset_index(drop=True), ref[clean].reset_index(drop=True), ref.lang.values[clean])
    res[spec.rstrip("/").split("/")[-2][:8]] = {"full": {k: v for k, v in full.items() if isinstance(v, float)}, "clean": {k: v for k, v in cl.items() if isinstance(v, float)}}
    print(spec, json.dumps(res[spec.rstrip("/").split("/")[-2][:8]]), flush=True)
json.dump(res, open(out, "w"), indent=1)
