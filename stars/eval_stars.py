"""Evaluate 5-class star-rating classifiers on stars/evals.   python stars/eval_stars.py --models A,B --evals stars/evals --out R.json
Label -> star by name: a digit 1-5 in the label ('1 star', '4 stars', '5'), or Very Negative / Negative / Neutral / Positive / Very Positive.
Metrics per set: acc (argmax = true stars), acc1 (off by at most one star), mae (|expected stars - true|); means over sets."""
import argparse, glob, json, os, re
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--max_len", type=int, default=512); args = ap.parse_args()
WORD = {"very negative": 1, "negative": 2, "neutral": 3, "positive": 4, "very positive": 5}
EV = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{args.evals}/*.parquet"))}
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
for spec in args.models.split(","):
    tok = AutoTokenizer.from_pretrained(spec); m = AutoModelForSequenceClassification.from_pretrained(spec, torch_dtype=torch.bfloat16).cuda().eval()
    labels = [m.config.id2label[i] for i in range(m.config.num_labels)]
    star = [int(re.search(r"[1-5]", l).group()) if re.search(r"[1-5]", l) else WORD[l.lower().replace("_", " ")] for l in labels]
    print(spec, dict(zip(labels, star)), flush=True); r = {}
    for k, df in EV.items():
        P = np.zeros((len(df), 5)); texts = df.text.tolist(); order = np.argsort([len(t) for t in texts])
        with torch.no_grad():
            for i in range(0, len(texts), args.bs):
                b = order[i:i + args.bs]; enc = tok([texts[j] for j in b], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
                p = torch.softmax(m(**enc).logits.float(), -1).cpu().numpy()
                for c, s in enumerate(star):
                    P[b, s - 1] += p[:, c]
        y = df.stars.values; pred = P.argmax(1) + 1; exp = P @ np.arange(1, 6)
        r[k] = dict(n=len(df), acc=float((pred == y).mean()), acc1=float((abs(pred - y) <= 1).mean()), mae=float(abs(exp - y).mean()))
        print(" ", k, {a: round(b, 4) for a, b in r[k].items()}, flush=True)
    for a in ("acc", "acc1", "mae"):
        r[f"_mean_{a}"] = float(np.mean([v[a] for kk, v in r.items() if not kk.startswith("_")]))
    print(spec, {a: round(b, 4) for a, b in r.items() if a.startswith("_")}, flush=True); res[spec] = r
    json.dump(res, open(args.out, "w"), indent=1)
