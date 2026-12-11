"""Evaluate emotion classifiers on BRIGHTER (emo7/evals).   python emo7/eval_emo7.py --models A,B --evals emo7/evals --out R.json
Model labels -> the 6 Ekman emotions by name: direct (anger, disgust, fear, joy, sadness, surprise; j-hartmann, xlm-emo-t), or the
GoEmotions -> Ekman grouping of Demszky et al. 2020 (our multilingual-emotions models). Softmax models: emotion score = sum of member
probabilities; multi-label (sigmoid) models: max over members. Per set: ROC AUC per emotion that the model has and that has both
classes (NaN columns skipped), macro over emotions; 'emo_auc' = AUC of any-emotion vs neutral (1 - P(neutral), or the max emotion score);
'hit' = share of texts with at least one gold emotion whose top predicted emotion is among them. COVERED = BRIGHTER sets in our 37 model
languages; summaries: mean over all 28 sets, over COVERED, over the rest."""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

E6 = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
GO = {"anger": ["anger", "annoyance", "disapproval"], "disgust": ["disgust"], "fear": ["fear", "nervousness"],
      "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride", "admiration", "desire", "caring"],
      "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"], "surprise": ["surprise", "realization", "confusion", "curiosity"]}
COVERED = ["chn", "deu", "eng", "esp", "hin", "ind", "ptbr", "ptmz", "ron", "rus", "swa", "swe", "tat", "ukr"]


def auc(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    if y.all() or not y.any():
        return None
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarise(r):
    out = {}
    for name, keys in (("all", [k for k in r if not k.startswith("_")]), ("covered", [f"brighter_{c}" for c in COVERED if f"brighter_{c}" in r]),
                       ("other", [k for k in r if not k.startswith("_") and k[9:] not in COVERED])):
        for m in ("macro_auc", "emo_auc", "hit"):
            v = [r[k][m] for k in keys if r[k].get(m) is not None]
            out[f"_{name}_{m}"] = float(np.mean(v)) if v else None
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--max_len", type=int, default=256); args = ap.parse_args()
    EV = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{args.evals}/*.parquet"))}
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for spec in args.models.split(","):
        tok = AutoTokenizer.from_pretrained(spec); m = AutoModelForSequenceClassification.from_pretrained(spec, torch_dtype=torch.bfloat16).cuda().eval()
        labels = [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
        multi = m.config.problem_type == "multi_label_classification" or "admiration" in labels
        cols = {e: [labels.index(l) for l in (GO[e] if "admiration" in labels else [e] if e in labels else []) if l in labels] for e in E6}
        cols = {e: c for e, c in cols.items() if c}; neu = labels.index("neutral") if "neutral" in labels else None
        print(spec, "multi" if multi else "softmax", {e: [labels[i] for i in c] for e, c in cols.items()}, "neutral" if neu is not None else "", flush=True)
        r = {}
        for k, df in EV.items():
            texts = df.text.astype(str).tolist(); order = np.argsort([len(t) for t in texts]); P = np.zeros((len(texts), len(labels)))
            with torch.no_grad():
                for i in range(0, len(texts), args.bs):
                    b = order[i:i + args.bs]; enc = tok([texts[j] for j in b], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
                    lg = m(**enc).logits.float(); P[b] = (torch.sigmoid(lg) if multi else torch.softmax(lg, -1)).cpu().numpy()
            S = {e: (P[:, c].max(1) if multi else P[:, c].sum(1)) for e, c in cols.items()}
            aucs = {e: auc(df[e].values, S[e]) for e in S if not df[e].isna().any()}
            aucs = {e: a for e, a in aucs.items() if a is not None}
            gold = df[[e for e in E6 if not df[e].isna().any()]].fillna(0).values.astype(bool)
            emo = (1 - P[:, neu]) if neu is not None else np.max(np.stack(list(S.values()), 1), 1)
            avail = [e for e in E6 if e in S and not df[e].isna().any()]; G = df[avail].values.astype(bool)
            top = np.stack([S[e] for e in avail], 1).argmax(1); has = G.any(1)
            r[k] = dict(n=len(df), aucs=aucs, macro_auc=float(np.mean(list(aucs.values()))) if aucs else None,
                        emo_auc=auc(gold.any(1), emo), hit=float(G[has, top[has]].mean()) if has.any() else None)
            print(" ", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r[k].items() if a != "aucs"}, flush=True)
        r.update(summarise(r)); print(spec, {a: (round(b, 4) if b is not None else None) for a, b in r.items() if a.startswith("_")}, flush=True)
        res[spec] = r; json.dump(res, open(args.out, "w"), indent=1)
