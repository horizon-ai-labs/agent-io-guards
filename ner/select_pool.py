"""More passages to label: every passage of a pool that is not selected yet is tagged with one of our own NER models; passages without any
predicted entity are cut to 15%, languages capped, the rest interleaved by language; pid + 200,000,000.   (GPU job, minutes)
python ner/select_pool.py MODEL OUT.parquet N_PER_LANG POOL.parquet SKIP.parquet [SKIP2.parquet ...]"""
import sys
import numpy as np, pandas as pd, torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
model, out, cap, pool, skip = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
df = pd.read_parquet(pool, columns=["pid", "text", "lang"]); have = set()
for s in skip:
    have |= set(pd.read_parquet(s, columns=["text"]).text)
n = df.text.str.len(); df = df[(n >= 120) & (n <= 1200)].drop_duplicates("text"); df = df[~df.text.isin(have)]
df["lang"] = df.lang.replace({"zho_Hans": "cmn_Hani"}); print("pool", len(df), flush=True)
df = df.sample(frac=1, random_state=1); df = df[df.groupby("lang").cumcount() < cap * 4].copy()
df["l"] = df.text.str.len(); df = df.sort_values("l").reset_index(drop=True); print("to tag", len(df), flush=True)
tok = AutoTokenizer.from_pretrained(model); m = AutoModelForTokenClassification.from_pretrained(model, torch_dtype=torch.bfloat16).cuda().eval()
O = next(int(i) for i, l in m.config.id2label.items() if l == "O"); ents = np.zeros(len(df), dtype=int); T = df.text.tolist()
with torch.no_grad():
    for i in range(0, len(T), 128):
        e = tok(T[i:i + 128], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
        p = m(input_ids=e.input_ids, attention_mask=e.attention_mask).logits.argmax(-1); hit = (p != O) & e.attention_mask.bool()
        ents[i:i + 128] = (hit[:, 1:] & ~hit[:, :-1]).sum(1).cpu().numpy()   # number of tagged stretches
df["n"] = ents; print("without entity", float((ents == 0).mean()), flush=True)
rng = np.random.default_rng(1); df = df[(df.n > 0) | (rng.random(len(df)) < .15)].sample(frac=1, random_state=2)
df["r"] = df.groupby("lang").cumcount(); lim = np.where(df.lang == "eng_Latn", 3 * cap, cap); df = df[df.r < lim].copy()
df["r"] = (df.r + rng.random(len(df))) / np.where(df.lang == "eng_Latn", 3, 1)
df = df.sort_values("r")[["pid", "text", "lang"]]; df["pid"] += 200_000_000; df.to_parquet(out, index=False)
print(len(df), df.lang.value_counts().to_dict(), df.text.str.len().mean())
