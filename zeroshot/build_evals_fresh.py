"""Fresh zero-shot test sets for the v2 gate (eval only, never trained on, scored once per final candidate).  .venv/bin/python zeroshot/build_evals_fresh.py OUTDIR
minds14 (PolyAI, CC-BY-4.0; spoken banking requests, 14 locales, 14 intents), injongo (Masakhane InjongoIntent, Apache-2.0; 17 languages, 40 intents), masakhanews (AFL-3.0; 16 languages, 7 news topics), gnad10 (CC-BY-NC-SA-4.0, German news sections),
brighter (CC-BY-4.0; texts with exactly one emotion, 28 languages), dbpedia (CC-BY-SA-3.0, 14 entity classes), trec (6 question types), fd_* (the 100-row development files of fastino/fast-decisions, Apache-2.0; single-label heads with at least 3 options)
Same format as zeroshot/build_evals.py."""
import collections, io, json, os, random, re, sys
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rng = random.Random(0); dl = lambda r, f: hf_hub_download(r, f, repo_type="dataset"); files = lambda r: [s.rfilename for s in HfApi().dataset_info(r).siblings]
pick = lambda R, n: rng.sample(R, min(n, len(R))); hum = lambda s: s.replace("_", " ").strip()


def save(name, template, labels, items):
    """items: (text, label, lang)"""
    items = [dict(text=t, gold=labels.index(l), lang=g) for t, l, g in items]; json.dump(dict(template=template, labels=[hum(x) for x in labels], items=items), open(f"{OUT}/{name}.json", "w"), ensure_ascii=False); print(name, len(labels), "labels", len(items), "items", flush=True)


r = open(dl("PolyAI/minds14", "README.md")).read(); N = re.findall(r"'\d+': (\w+)", r[r.find("intent_class"):])[:14]; I = []
for f in files("PolyAI/minds14"):
    if f.endswith("00000-of-00001.parquet") and not f.startswith("all"):
        d = pd.read_parquet(dl("PolyAI/minds14", f), columns=["transcription", "intent_class"]).dropna(); I += [(t, N[c], f[:5]) for t, c in pick([x for x in d.itertuples(index=False, name=None) if len(x[0]) > 5], 150)]
save("minds14", "This request is about {}.", N, I)
I = []
for f in files("masakhane/InjongoIntent"):
    if f.endswith("/test.jsonl"): I += pick([(x["text"], x["intent"], f[:3]) for x in map(json.loads, open(dl("masakhane/InjongoIntent", f)))], 150)
save("injongo", "This request is about {}.", sorted({x[1] for x in I}), I)
I = []
for f in files("masakhane/masakhanews"):
    if f.endswith("/test.tsv"): d = pd.read_csv(dl("masakhane/masakhanews", f), sep="\t").dropna(subset=["headline", "text", "category"]); I += pick([(f"{h}\n{t}"[:1500], c, f[5:8]) for h, t, c in zip(d.headline, d.text, d.category)], 100)
save("masakhanews", "This news is about {}.", sorted({x[1] for x in I}), I)
L = dict(zip(range(9), ["the web and technology", "society and human interest", "international politics", "business", "sports", "domestic politics", "media", "science", "culture"])); d = pd.read_parquet(dl("community-datasets/gnad10", "data/test-00000-of-00001.parquet"))
save("gnad10", "This news article is about {}.", list(L.values()), pick([(t[:1500], L[c], "de") for t, c in zip(d.text, d.label)], 700))
E = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]; I = []
for f in files("brighter-dataset/BRIGHTER-emotion-categories"):
    if "/test-" in f: d = pd.read_parquet(dl("brighter-dataset/BRIGHTER-emotion-categories", f)); I += pick([(x["text"], str(x["emotions"][0]), f[:3]) for x in d.to_dict("records") if x["emotions"] is not None and len(x["emotions"]) == 1 and x["emotions"][0] in E], 100)
save("brighter", "This text expresses {}.", E, I)
L = ["company", "educational institution", "artist", "athlete", "office holder", "means of transportation", "building", "natural place", "village", "animal", "plant", "album", "film", "written work"]; d = pd.read_parquet(dl("fancyzhx/dbpedia_14", "dbpedia_14/test-00000-of-00001.parquet"))
d = d.sample(700, random_state=0); save("dbpedia", "This text is about a {}.", L, [(f"{a.strip()}. {b.strip()}", L[c], "en") for a, b, c in zip(d.title, d.content, d.label)])
T = dict(ABBR="an abbreviation", ENTY="a thing", DESC="a description or explanation", HUM="a person or group", LOC="a place", NUM="a number"); R = [json.loads(x) for x in open(dl("SetFit/TREC-QC", "test.jsonl"))]; print(R[0])
c = next(k for k in R[0] if str(R[0][k]).split(":")[0] in T); save("trec", "The answer to this question is {}.", list(T.values()), [(x["text"], T[str(x[c]).split(":")[0]], "en") for x in R])
for f in files("fastino/fast-decisions"):
    if f.endswith(".jsonl"):
        H = collections.defaultdict(list)
        for x in map(json.loads, open(dl("fastino/fast-decisions", f))):
            for c in x["output"]["classifications"]:
                if not c.get("multi_label") and len(c["true_label"]) == 1 and len(c["labels"]) >= 3: H[c["task"]].append((x["input"], c))
        for t, R in H.items():
            L = sorted({l for _, c in R for l in c["labels"]})
            if all(len(c["labels"]) == len(L) for _, c in R): save(f"fd_{f[:-6]}_{t}", "This example is {}.", L, [(a, c["true_label"][0], "en") for a, c in R])
