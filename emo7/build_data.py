"""Product 30 training data from teacher-labelled mined lines (emo7/run_label.sh shards). Soft 7-class targets (j-hartmann label order).
Neutral cap (written before labelling finished): per language, rows whose teacher argmax is neutral are capped at NEUTRAL_MAX (40%) of
that language's kept rows. Val = 4% by text hash.
python emo7/build_data.py OUT_DIR SHARD.parquet...  -> train.parquet / val.parquet (text, lang, p_*), stats.json"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
out = sys.argv[1]; NEUTRAL_MAX = float(os.environ.get("NEUTRAL_MAX", .4))
C7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]; P = [f"p_{c}" for c in C7]
d = pd.concat([pd.read_parquet(p) for p in sys.argv[2:]], ignore_index=True).drop_duplicates("text")
d["top"] = np.array(C7)[d[P].values.argmax(1)]
st = dict(labelled=len(d), top_before=d.top.value_counts().to_dict())
keep = []
for lang, g in d.groupby("lang"):
    emo, neu = g[g.top != "neutral"], g[g.top == "neutral"]
    nmax = int(NEUTRAL_MAX / (1 - NEUTRAL_MAX) * len(emo)); keep += [emo, neu.sample(min(len(neu), nmax), random_state=0)]
d = pd.concat(keep).sample(frac=1, random_state=0).reset_index(drop=True)
st.update(kept=len(d), top_after=d.top.value_counts().to_dict(), by_lang=d.lang.value_counts().to_dict())
isval = d.text.map(lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 25 == 0)
os.makedirs(out, exist_ok=True)
d[~isval][["text", "lang"] + P].to_parquet(f"{out}/train.parquet", index=False); d[isval][["text", "lang"] + P].to_parquet(f"{out}/val.parquet", index=False)
st["train"], st["val"] = int((~isval).sum()), int(isval.sum()); json.dump(st, open(f"{out}/stats.json", "w"), indent=1)
print(json.dumps({k: v for k, v in st.items() if k != "by_lang"}, indent=1))
