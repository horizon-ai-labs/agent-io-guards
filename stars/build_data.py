"""Product 29 training data from teacher-labelled mined lines (stars/run_label.sh shards).
Keep p_review >= .5 (teacher: a user review). Star balance (web reviews skew to 5 stars): per language, each teacher-argmax star bin is
capped at CAP_X x the smallest non-empty bin of that language, but never below MIN_CAP rows. Val = 4% of the kept rows (by text hash).
python stars/build_data.py OUT_DIR SHARD.parquet... [env CAP_X=3 MIN_CAP=300] -> train.parquet / val.parquet (text, lang, p1..p5), stats.json"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
out = sys.argv[1]; CAP_X, MIN_CAP = float(os.environ.get("CAP_X", 3)), int(os.environ.get("MIN_CAP", 300))
P = [f"p{k}" for k in range(1, 6)]
d = pd.concat([pd.read_parquet(p) for p in sys.argv[2:]], ignore_index=True).drop_duplicates("text")
st = dict(labelled=len(d), review_rate=round(float((d.p_review >= .5).mean()), 4))
d = d[d.p_review >= .5].copy(); d["star"] = d[P].values.argmax(1) + 1
st["reviews"] = len(d); st["star_dist_before"] = d.star.value_counts().sort_index().to_dict()
keep = []
for lang, g in d.groupby("lang"):
    cnt = g.star.value_counts(); cap = max(MIN_CAP, int(CAP_X * cnt.min()))
    keep += [x.sample(min(len(x), cap), random_state=0) for _, x in g.groupby("star")]
d = pd.concat(keep).sample(frac=1, random_state=0).reset_index(drop=True)
st["kept"] = len(d); st["star_dist_after"] = d.star.value_counts().sort_index().to_dict(); st["by_lang"] = d.lang.value_counts().to_dict()
isval = d.text.map(lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 25 == 0)
os.makedirs(out, exist_ok=True)
d[~isval][["text", "lang"] + P].to_parquet(f"{out}/train.parquet", index=False); d[isval][["text", "lang"] + P].to_parquet(f"{out}/val.parquet", index=False)
st["train"], st["val"] = int((~isval).sum()), int(isval.sum()); json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(st, indent=1))
