"""Passages to relabel: the October pool (47 languages), those without any entity in the October labels cut to 15%, languages interleaved
(English three times as often).   python ner/select_passages.py OUT.parquet LABEL.jsonl..."""
import json, random, sys
import pandas as pd
R = random.Random(0); L = {}
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if r["ents"] or R.random() < .15:
            L.setdefault(r["lang"], {})[r["pid"]] = r["text"]
rows = []
for lang, d in sorted(L.items()):
    ks = sorted(d); R.shuffle(ks)
    rows += [((i + R.random()) / (3 if lang == "eng_Latn" else 1), k, d[k], lang) for i, k in enumerate(ks)]
rows.sort(); df = pd.DataFrame([r[1:] for r in rows], columns=["pid", "text", "lang"]); df.to_parquet(sys.argv[1], index=False)
print(len(df), df.head(200000).lang.value_counts().to_dict(), df.text.str.len().mean())
