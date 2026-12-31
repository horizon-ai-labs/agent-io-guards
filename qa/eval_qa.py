"""Evaluate extractive QA models (SQuAD-v2 style) on qa/evals.   python qa/eval_qa.py --models A,B --evals DIR --out R.json [--max_len 384]
Contexts are split into windows (stride 128); the answer is the best span (end >= start, <= 30 tokens) over windows by start+end logit;
'no answer' when the CLS score beats the best span (SQuAD-v2 rule, null threshold 0). Metrics per set: EM and F1 against any gold
answer (unanswerable: correct iff the prediction is empty). Normalisation: lowercase, strip punctuation and English articles; F1 over
whitespace tokens, or over characters for text in CJK/Thai scripts (as MLQA does for zh). Summary: mean F1/EM over xquad_*, mlqa_* and
both together ('_xm'); tydiqa_dev (in-domain for our model) and squad2_dev_en reported separately. Also *_forced: always take the
best span (no 'no answer'), the usual way XQuAD/MLQA are scored since they contain no unanswerable questions."""
import argparse, collections, glob, json, os, re, string, unicodedata
import numpy as np, pandas as pd, torch
import tokenizers; assert tokenizers.__version__ not in ("0.23.1", "0.23.2"), "this tokenizers version drops overflow windows (train/windows.py)"

PUNCT = set(string.punctuation) | {"«", "»", "„", "“", "”", "‘", "’", "。", "，", "、", "！", "？", "：", "；", "（", "）", "《", "》", "「", "」", "¿", "¡", "।", "؟", "،"}
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯฀-๿]")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower(); s = "".join(c for c in s if c not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def toks(s):
    s = norm(s); return [c for c in s if not c.isspace()] if CJK.search(s) else s.split()


def f1(pred, gold):
    p, g = toks(pred), toks(gold)
    if not p or not g:
        return float(p == g)
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def score(pred, golds):
    if not golds:
        return float(pred == ""), float(pred == "")
    return max(float(norm(pred) == norm(g)) for g in golds), max(f1(pred, g) for g in golds)


def summarise(r):
    out = {}
    for name, pre in (("xquad", "xquad_"), ("mlqa", "mlqa_"), ("xm", ("xquad_", "mlqa_"))):
        ks = [k for k in r if not k.startswith("_") and k.startswith(pre)]
        for m in ("f1", "em", "f1_forced", "em_forced"):
            out[f"_{name}_{m}"] = float(np.mean([r[k][m] for k in ks])) if ks else None
    return out


def cap_q(tok, q, n=64):
    """Questions longer than n tokens are cut (else max_len - question < stride and the tokenizer panics)."""
    ids = tok(q, add_special_tokens=False)["input_ids"]
    return [x if len(i) <= n else tok.decode(i[:n]) for x, i in zip(q, ids)]


@torch.no_grad()
def predict(model, tok, q, c, max_len, stride=128, bs=32):
    q = cap_q(tok, q)
    enc = tok(q, c, truncation="only_second", max_length=max_len, stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True, padding=True)
    smap = enc.pop("overflow_to_sample_mapping"); offs = enc.pop("offset_mapping"); seq = [enc.sequence_ids(i) for i in range(len(enc["input_ids"]))]
    best = [(-1e9, "")] * len(q); null = [1e9] * len(q)
    ids = torch.tensor(enc["input_ids"]); att = torch.tensor(enc["attention_mask"])
    for s in range(0, len(ids), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(input_ids=ids[s:s + bs].cuda(), attention_mask=att[s:s + bs].cuda())
        S, E = o.start_logits.float().cpu().numpy(), o.end_logits.float().cpu().numpy()
        for j in range(len(S)):
            w = s + j; i = smap[w]; ctx = np.array([x == 1 for x in seq[w]]); st, en = S[j].copy(), E[j].copy()
            null[i] = min(null[i], st[0] + en[0]); st[~ctx] = -1e9; en[~ctx] = -1e9
            top_s, top_e = np.argsort(-st)[:20], np.argsort(-en)[:20]
            for a in top_s:
                for b in top_e:
                    if b < a or b - a > 30 or st[a] < -1e8 or en[b] < -1e8:
                        continue
                    v = st[a] + en[b]
                    if v > best[i][0]:
                        best[i] = (v, c[i][offs[w][a][0]:offs[w][b][1]])
    return [b[1] if b[0] > n else "" for b, n in zip(best, null)], [b[1] for b in best]


if __name__ == "__main__":
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_len", type=int, default=384); args = ap.parse_args()
    EV = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{args.evals}/*.parquet"))}
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for spec in args.models.split(","):
        tok = AutoTokenizer.from_pretrained(spec); m = AutoModelForQuestionAnswering.from_pretrained(spec).cuda().eval(); r = {}
        for k, df in EV.items():
            P, F = [], []
            for s in range(0, len(df), 256):
                a, b = predict(m, tok, df.question.iloc[s:s + 256].tolist(), df.context.iloc[s:s + 256].tolist(), args.max_len); P += a; F += b
            sc = [score(p, list(g)) for p, g in zip(P, df.answers)]; fc = [score(p, list(g)) for p, g in zip(F, df.answers)]
            r[k] = dict(n=len(df), em=float(np.mean([a for a, _ in sc])), f1=float(np.mean([b for _, b in sc])), no_answer_rate=float(np.mean([p == "" for p in P])),
                        em_forced=float(np.mean([a for a, _ in fc])), f1_forced=float(np.mean([b for _, b in fc])))
            if "lang" in df:
                r[k]["f1_by_lang"] = {l: float(np.mean([sc[i][1] for i in np.where(df.lang.values == l)[0]])) for l in sorted(df.lang.unique())}
            print(" ", spec, k, {a: round(b, 3) for a, b in r[k].items() if isinstance(b, float)}, flush=True)
        r.update(summarise(r)); print(spec, {a: (round(b, 4) if b is not None else None) for a, b in r.items() if a.startswith("_")}, flush=True)
        res[spec] = r; json.dump(res, open(args.out, "w"), indent=1)
