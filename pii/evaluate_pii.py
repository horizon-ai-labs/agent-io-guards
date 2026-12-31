"""Label-agnostic PII redaction benchmark for token-classification models (ours and competitors).

python pii/evaluate_pii.py --models a,b --out results.json [--ours_data <pii data dir with eval/>]

For each benchmark we have gold character spans marked must-redact (and optionally may-redact).
Metrics (all ignore entity types, because every model has its own label set):
  redact_recall     share of must-redact characters (non-space) that the model masks
  redact_precision  share of masked characters that fall in any gold span (must or may)
  entity_recall     share of must-redact spans that are >= 90% covered
Models run through transformers' token-classification pipeline (aggregation="simple") on overlapping windows (train/windows.py).
"""
import argparse, json, os, re, sys, time
from collections import defaultdict
import numpy as np, torch
from datasets import load_dataset
from transformers import pipeline, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from windows import windows

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="")
ap.add_argument("--out", default="")
ap.add_argument("--ours_data", default="")
ap.add_argument("--max_docs", type=int, default=600)
ap.add_argument("--sets", default="", help="comma list of benchmark names to run (default all)")
ap.add_argument("--trust_remote_code", action="store_true")
ap.add_argument("--save_preds", action="store_true")
ap.add_argument("--dump", default="", help="only write the benchmarks to this directory (<name>.jsonl: text, must, may) and stop")
args = ap.parse_args()


def bench():
    B = {}
    # RedactionBench: realistic documents; spans 'mandatory' (must) vs 'contextual' (may)
    rows = []
    for r in load_dataset("RedactionBench/RedactionBench", split="test"):
        must = [(s["start"], s["end"]) for s in r["spans"] if s["label"] == "mandatory"]
        may = [(s["start"], s["end"]) for s in r["spans"] if s["label"] != "mandatory"]
        rows.append((r["raw_text"], must, may))
    B["redactionbench"] = rows
    # TonicAI Privacy-Bench: emails; all annotated spans are must
    rows = []
    for cfg in ["aaron_pfizer", "camille_nike", "elena_stripe", "hannah_salesforce", "malik_spotify", "marcus_boeing"]:
        for r in load_dataset("TonicAI/Privacy-Bench", "ground_truth_spans", split=cfg):
            rows.append((r["text"], [(s["start"], s["end"]) for s in r["ground_truth_spans"]], []))
    B["privacy_bench"] = rows
    # TAB (ECHR court cases, test split, first annotator per doc): DIRECT identifiers must, QUASI may
    rows, seen = [], set()
    for r in load_dataset("ildpil/text-anonymization-benchmark", split="test"):
        if r["doc_id"] in seen:
            continue
        seen.add(r["doc_id"])
        must = [(m["start_offset"], m["end_offset"]) for m in r["entity_mentions"] if m["identifier_type"] == "DIRECT"]
        may = [(m["start_offset"], m["end_offset"]) for m in r["entity_mentions"] if m["identifier_type"] == "QUASI"]
        rows.append((r["text"], must, may))
    B["tab_echr"] = rows
    # Russian PII benchmark (tokens + BIO tags -> char spans)
    rows = []
    for r in load_dataset("redmadrobot-rnd/pii_benchmark", split="test"):
        text = r["text"]; toks = json.loads(r["tokens"]); tags = json.loads(r["ner_tags"])
        pos, spans, cur = 0, [], None
        for t, g in zip(toks, tags):
            i = text.find(t, pos)
            if i < 0:
                continue
            pos = i + len(t)
            if g == "O":
                if cur: spans.append(tuple(cur)); cur = None
            elif g.startswith("B-") or cur is None:
                if cur: spans.append(tuple(cur))
                cur = [i, pos]
            else:
                cur[1] = pos
        if cur: spans.append(tuple(cur))
        rows.append((text, spans, []))
    B["ru_pii_benchmark"] = rows
    # third-party multilingual benchmarks released in Sep/Oct 2026 (after our models were trained); must = direct identifiers,
    # may = organisations / dates / job / medical fields (not every redactor treats them as personal data)
    import pandas as pd
    from huggingface_hub import hf_hub_download as hd
    if not args.sets or "ar_pii_eval" in args.sets:
        d = pd.read_parquet(hd("Bayanat-Labs/arabic-pii-eval", "data/test.parquet", repo_type="dataset"))   # CC-BY-4.0, Arabic dialects
        B["ar_pii_eval"] = [(t, [(x["start"], x["end"]) for x in sp], []) for t, sp in zip(d.text, d.spans)]
    if not args.sets or "fr_pii_bench" in args.sets:
        d = pd.read_json(hd("JaqueBill/fr-pii-bench", "fr_pii_bench_v0.jsonl", repo_type="dataset"), lines=True)   # CC-BY-4.0, French documents
        B["fr_pii_bench"] = [(t, [(x["start"], x["end"]) for x in es if x["label"] != "COMPANY"], [(x["start"], x["end"]) for x in es if x["label"] == "COMPANY"])
                             for t, es in zip(d.text, d.entities)]
    if not args.sets or "ko_kdpii" in args.sets:
        d = pd.read_json(hd("1T/veil-pii-ko-stress", "leakage/kdpii_test_dedup.jsonl", repo_type="dataset"), lines=True)   # CC-BY-4.0, Korean dialogue
        d = d.sample(frac=1.0, random_state=0)
        MAY = {"ORGANIZATION", "DATE"}
        B["ko_kdpii"] = [(t, [(x["start"], x["end"]) for x in sp if x["label"] not in MAY], [(x["start"], x["end"]) for x in sp if x["label"] in MAY]) for t, sp in zip(d.text, d.spans)]
    if not args.sets or "tr_kvkk" in args.sets:
        d = pd.read_json(hd("newmindai/nm-kvkk-pii-6K", "bio/test.jsonl", repo_type="dataset"), lines=True)   # Apache-2.0, Turkish documents
        MAY = {"company_name", "job_title", "medical_condition", "medical_procedure", "blood_type"}
        rows = []
        for t, tags, st, en in zip(d.text, d.ner_tags, d.token_starts, d.token_ends):
            spans, cur = [], None
            for g, a, b in zip(tags, st, en):
                if g == "O" or g.startswith("B-") or (cur and cur[2] != g[2:]):
                    if cur: spans.append(tuple(cur)); cur = None
                if g != "O":
                    cur = [a, b, g[2:]] if cur is None else [cur[0], b, cur[2]]
            if cur: spans.append(tuple(cur))
            rows.append((t, [(a, b) for a, b, l in spans if l not in MAY], [(a, b) for a, b, l in spans if l in MAY]))
        B["tr_kvkk"] = rows
    # test sets of the v2 release (pre-registered 2026-12-31): loaded only when named in --sets
    if "de_syntriq" in args.sets.split(","):
        d = [json.loads(l) for l in open(hd("syntriq/german-pii-benchmark", "test.jsonl", repo_type="dataset", revision="f8e92bab65d0fa8486f07d9fabdcd37fd971e493"))]   # Apache-2.0, German documents
        B["de_syntriq"] = [(r["text"], [(x["start"], x["end"]) for x in r["entities"]], []) for r in d]
    if "es_galerna" in args.sets.split(","):
        d = [json.loads(l) for l in open(hd("galerna/spanish-business-pii-bench", "data/test.jsonl", repo_type="dataset", revision="c517ddc6a11ec8296ee4cc3f5046ccf120f88ebb"))]   # CC-BY-4.0, Spanish business documents
        B["es_galerna"] = [(r["text"], [(x["start"], x["end"]) for x in r["spans"] if x["label"] != "ORG"], [(x["start"], x["end"]) for x in r["spans"] if x["label"] == "ORG"]) for r in d]
    # our own held-out sets (in-distribution for our model)
    if args.ours_data:
        import pandas as pd, glob
        for p in sorted(glob.glob(f"{args.ours_data}/eval/*.parquet")):
            df = pd.read_parquet(p).sample(frac=1.0, random_state=0).head(args.max_docs)
            B["ours_" + os.path.basename(p)[:-8]] = [(t, [(s, e) for s, e, _ in json.loads(sj)], []) for t, sj in zip(df.text, df.spans_json)]
    if args.sets:
        B = {k: v for k, v in B.items() if k in args.sets.split(",")}
    for k in B:
        B[k] = B[k][: args.max_docs]
        print("bench", k, len(B[k]), "docs", sum(len(x[1]) for x in B[k]), "must spans", flush=True)
    return B


def score(text, must, may, pred):
    n = len(text)
    ws = np.array([not c.isspace() for c in text], bool)
    gm = np.zeros(n, bool); ga = np.zeros(n, bool); pm = np.zeros(n, bool)
    for s, e in must: gm[s:e] = True; ga[s:e] = True
    for s, e in may: ga[s:e] = True
    for s, e in pred: pm[max(0, s):min(n, e)] = True
    cov = [((pm[s:e] & ws[s:e]).sum() / max(1, ws[s:e].sum())) >= 0.9 for s, e in must]
    return (gm & pm & ws).sum(), (gm & ws).sum(), (pm & ga & ws).sum(), (pm & ws).sum(), sum(cov), len(cov)


B = bench()
if args.dump:
    os.makedirs(args.dump, exist_ok=True)
    for k, rows in B.items():
        with open(f"{args.dump}/{k}.jsonl", "w") as f:
            f.writelines(json.dumps(dict(text=t, must=[list(x) for x in m], may=[list(x) for x in y]), ensure_ascii=False) + "\n" for t, m, y in rows)
    raise SystemExit
results = json.load(open(args.out)) if os.path.exists(args.out) else {}
for name in args.models.split(","):
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=args.trust_remote_code)
        ml = tok.model_max_length if tok.model_max_length < 100000 else 512
        nlp = pipeline("token-classification", model=name, tokenizer=tok, aggregation_strategy="simple", device=0,
                       trust_remote_code=args.trust_remote_code, dtype=torch.bfloat16)
        size = min(ml, 2048)
    except Exception as e:
        print("LOAD FAIL", name, repr(e)[:400], flush=True)
        results[name] = {"error": repr(e)[:400]}
        continue
    res = {}
    for bname, rows in B.items():
        acc = np.zeros(6); saved = []
        for text, must, may in rows:
            try:
                ents = []
                for _, o in windows(tok, text, size - 8, min(128, size // 4)):  # 8 spare tokens: a cut text can tokenize slightly longer
                    o = [x for x in o if x[1] > x[0]]
                    if o: ents += [dict(x, start=x["start"] + o[0][0], end=x["end"] + o[0][0]) for x in nlp(text[o[0][0]:o[-1][1]]) if x.get("start") is not None]
            except Exception as e:
                print("predict fail", name, bname, repr(e)[:200], flush=True); ents = []
            pred = [(int(x["start"]), int(x["end"])) for x in ents if x.get("start") is not None
                    and str(x.get("entity_group", x.get("entity", ""))).upper() not in ("O", "")]
            acc += score(text, must, may, pred)
            if args.save_preds:
                saved.append(dict(text=text, must=must, may=may, pred=pred,
                                  ents=[(int(x["start"]), int(x["end"]), str(x.get("entity_group"))) for x in ents]))
        r = dict(redact_recall=acc[0] / max(1, acc[1]), redact_precision=acc[2] / max(1, acc[3]), entity_recall=acc[4] / max(1, acc[5]))
        r = {k: float(v) for k, v in r.items()}
        r["redact_f1"] = 2 * r["redact_recall"] * r["redact_precision"] / max(1e-9, r["redact_recall"] + r["redact_precision"])
        res[bname] = r
        if args.save_preds:
            pdir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "preds"); os.makedirs(pdir, exist_ok=True)
            json.dump(saved, open(f"{pdir}/{name.strip('/').replace('/', '__')[-60:]}__{bname}.json", "w"))
        print(f"{name[-50:]:50s} {bname:24s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
    res["_meta"] = dict(seconds=time.time() - t0)
    results[name] = res
    json.dump(results, open(args.out, "w"), indent=1)
    del nlp; torch.cuda.empty_cache()
