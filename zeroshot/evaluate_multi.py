"""Zero-shot classifiers on sets where several labels can apply (build_evals_multi.py): every model gives one independent score per label.
python zeroshot/evaluate_multi.py --models a,b --evals DIR --out res.json
Ours: a directory or Hub model with a token-classification head is the single-pass classifier (sigmoid), with two classes the NLI classifier (P(entailment), as the pipeline does with multi_label=True). GLiNER2 and GLiClass go through their own library.
ap_text: average precision over the labels of a text (texts with at least one right and one wrong label). ap_label: average precision over the texts for a label, mean over labels with at least 10 texts (needs scores that compare across texts).
f1_50: micro-F1 with every label at .5 or more. f1_best: micro-F1 at the best single threshold of that set (an upper bound, chosen on the same texts)."""
import argparse, glob, json, os, sys
import numpy as np, torch
from sklearn.metrics import average_precision_score
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--models", required=True); A("--evals", required=True); A("--out", required=True); A("--bs", type=int, default=32); A("--max_len", type=int, default=1024); a = ap.parse_args()
TASK = [("expresses", "emotion"), ("about", "topic"), ("mentions", "aspect"), ("contains", "content"), ("genre", "genre")]


def load(name):
    """-> f(texts, labels, template) -> scores [texts, labels]"""
    if "gliner" in name.lower():
        from gliner2 import AutoExtractor
        m = AutoExtractor.from_pretrained(name).cuda().eval()
        def f(x, L, t):
            k = next(v for w, v in TASK if w in t); out = m.batch_classify_text(x, {k: dict(labels=L, multi_label=True, cls_threshold=0.)}, batch_size=a.bs, include_confidence=True)
            return [[{d["label"]: d["confidence"] for d in o[k]}[l] for l in L] for o in out]
        return f
    if "gliclass" in name.lower():
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline
        from transformers import AutoTokenizer
        p = ZeroShotClassificationPipeline(GLiClassModel.from_pretrained(name), AutoTokenizer.from_pretrained(name, add_prefix_space=True), max_classes=200, max_length=a.max_len, classification_type="multi-label", device="cuda:0", progress_bar=False)
        return lambda x, L, t: [[{d["label"]: d["score"] for d in o}[l] for l in L] for o in p(x, L, batch_size=a.bs, threshold=0.)]
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name); c = AutoConfig.from_pretrained(name)
    if "TokenClassification" in c.architectures[0]:
        from single_pass import build, label_logits
        m = AutoModelForTokenClassification.from_pretrained(name).cuda().eval()
        return lambda x, L, t: [s.sigmoid().tolist() for k in range(0, len(x), a.bs) for s in label_logits(m, tok, [build(v, L, t.replace("{}", "...")) for v in x[k : k + a.bs]], [L] * len(x[k : k + a.bs]), a.max_len)]
    m = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.bfloat16).cuda().eval(); ei = next(int(k) for k, v in c.id2label.items() if v.lower().startswith("entail"))
    def f(x, L, t):
        P = [(v, t.format(l)) for v in x for l in L]; s = []
        for k in range(0, len(P), 128): s += m(**tok([p[0] for p in P[k : k + 128]], [p[1] for p in P[k : k + 128]], truncation="only_first", max_length=a.max_len, padding=True, return_tensors="pt").to("cuda")).logits.float().softmax(-1)[:, ei].tolist()
        return np.reshape(s, (len(x), len(L)))
    return f


def metrics(s, y):
    f1 = lambda t: 2 * (y & (s >= t)).sum() / max(1, y.sum() + (s >= t).sum()); k = (y.sum(1) > 0) & (y.sum(1) < y.shape[1]); c = (y.sum(0) >= 10) & (y.sum(0) < len(y))
    return dict(ap_text=np.mean([average_precision_score(y[i], s[i]) for i in np.flatnonzero(k)]), ap_label=np.mean([average_precision_score(y[:, j], s[:, j]) for j in np.flatnonzero(c)]), f1_50=f1(.5), f1_best=max(f1(t) for t in np.quantile(s, np.linspace(.02, .998, 200))), per_text=(s >= .5).sum(1).mean(), gold=y.sum(1).mean())


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); E = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{a.evals}/*.json"))}; R = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.models.split(","):
    try: f = load(name); R[name] = {}
    except Exception as e: print("LOAD FAIL", name, repr(e)[:400], flush=True); continue
    for k, d in E.items():
        y = np.zeros((len(d["items"]), len(d["labels"])), bool)
        for i, x in enumerate(d["items"]): y[i, x["gold"]] = True
        try:
            with torch.inference_mode(): s = np.asarray(f([x["text"] for x in d["items"]], d["labels"], d["template"]), float)
        except Exception as e: print("FAIL", name, k, repr(e)[:400], flush=True); continue
        R[name][k] = {m: round(float(v), 4) for m, v in metrics(s, y).items()}; print(f"{name[-40:]:40s} {k:16s}", R[name][k], flush=True); json.dump(R, open(a.out, "w"), indent=1)
    del f; torch.cuda.empty_cache()
    if R[name]: print(f"{name[-40:]:40s} {'MEAN':16s}", {m: round(float(np.mean([v[m] for v in R[name].values()])), 4) for m in ("ap_text", "ap_label", "f1_50", "f1_best")}, flush=True)
