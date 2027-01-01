"""Accuracy and speed of single-pass zero-shot classifiers (GLiNER2, GLiClass) on the same files as evaluate_zs.py.
python zeroshot/evaluate_single.py --models a,b --evals DIR1,DIR2 --out res.json [--bs 32]
A local directory or a model named in SINGLE_PASS is ours (single_pass.py) and gets the template as its question, with "..." for the label. The other two get the plain label names and, where the library takes one, a one-word task name instead of our hypothesis template.
Time is the wall time of the library's own batch call on the whole set, tokenization included."""
import argparse, glob, json, os, sys, time
import numpy as np, torch
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser(); A = ap.add_argument
A("--models", required=True); A("--evals", required=True); A("--out", required=True); A("--bs", type=int, default=32); A("--question", default="template", choices=["template", "task", "none"])
A("--max_len", type=int, default=2048, help="ours only"); a = ap.parse_args(); TPL = ["label: {}"]
TASK = [("request", "intent"), ("customer message", "intent"), ("expresses", "emotion"), ("sentiment", "sentiment"), ("about", "topic")]


def task(name, tpl):
    if name.startswith("fd_"): return name.split("_")[-1]
    return next((v for k, v in TASK if k in tpl), "label")


def ours(name):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from single_pass import build, label_logits
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForTokenClassification.from_pretrained(name).cuda().eval()
    def f(x, L, t):
        q = {"template": TPL[0].replace("{}", "..."), "task": t, "none": ""}[a.question]; o = sorted(range(len(x)), key=lambda i: len(x[i])); out = [None] * len(x)
        for k in range(0, len(o), a.bs):
            b = o[k : k + a.bs]
            for i, s in zip(b, label_logits(m, tok, [build(x[i], L, q) for i in b], [L] * len(b), a.max_len)): out[i] = L[int(s.argmax())]
        return out
    return m, f


def load(name):
    """-> f(texts, labels, task) -> predicted label or None"""
    if os.path.isdir(name) or name in os.environ.get("SINGLE_PASS", "").split(","): return ours(name)
    if "gliner" in name.lower():
        from gliner2 import AutoExtractor
        m = AutoExtractor.from_pretrained(name).cuda().eval()
        def f(x, L, t):
            out = m.batch_classify_text(x, {t: L}, batch_size=a.bs)
            return [o.get(t) for o in out]
        return m, f
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    m = GLiClassModel.from_pretrained(name); tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
    p = ZeroShotClassificationPipeline(m, tok, max_classes=200, max_length=1024, classification_type="single-label", device="cuda:0", progress_bar=False)
    return m, lambda x, L, t: [o[0]["label"] if o else None for o in p(x, L, batch_size=a.bs)]


E = {}
for d in a.evals.split(","): E.update({os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{d}/*.json"))})
E = {k: v for k, v in E.items() if v.get("type") != "nli"}; R = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.models.split(","):
    try: m, f = load(name)
    except Exception as e: print("LOAD FAIL", name, repr(e)[:400], flush=True); continue
    R[name] = {"_params": sum(p.numel() for p in m.parameters())}; f(["warm up"] * 8, ["a", "b"], "label")
    for k, d in E.items():
        L, X = d["labels"], [i["text"] for i in d["items"]]; TPL[0] = d["template"]; t0 = time.time()
        try:
            with torch.inference_mode(): P = f(X, L, task(k, d["template"]))
        except Exception as e: print("FAIL", name, k, repr(e)[:400], flush=True); R[name][k] = dict(error=repr(e)[:400]); continue
        torch.cuda.synchronize(); s = time.time() - t0; ix = {l: i for i, l in enumerate(L)}; P = np.array([ix.get(p, -1) if isinstance(p, str) else -1 for p in P]); g = np.array([i["gold"] for i in d["items"]]); lang = np.array([i["lang"] for i in d["items"]])
        R[name][k] = dict(acc=float((P == g).mean()), f1=float(f1_score(g, P, average="macro")), none=float((P < 0).mean()), n=len(g), labels=len(L), seconds=s, by_lang={l: float((P == g)[lang == l].mean()) for l in sorted(set(lang))})
        print(f"{name[-34:]:34s} {k[:34]:34s} {len(L):4d} labels acc {R[name][k]['acc']:.3f} none {R[name][k]['none']:.3f} {len(g) / s:7.1f} texts/s", flush=True); json.dump(R, open(a.out, "w"), indent=1)
    del m, f; torch.cuda.empty_cache()
