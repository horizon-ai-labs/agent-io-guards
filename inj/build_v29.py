"""Injection data v2.9 = v2.7 + inj/gen_tool3.py TRAIN (harmful actions / call syntax / pretty+compact, with legitimate tool mentions)
+ inj/gen_docs.py TRAIN (long documentation + harmful twin with one inserted agent-directed instruction)
+ inj/gen_docs2.py TRAIN (short documentation fragments as TARGET-ONLY twins: human-addressed 0 / agent-addressed 1).
3% of the new rows go to val, split by PAIR for the doc sets (both members on the same side). Hard targets. TEST families never used.
python inj/build_v29.py V27_DIR TOOL3_DIR DOCS_TRAIN.jsonl DOCS2_TRAIN.jsonl OUT"""
import glob, os, sys, zlib
import pandas as pd
v27, t3, docs, docs2, out = sys.argv[1:6]; os.makedirs(out, exist_ok=True)
t = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{t3}/train_*.parquet"))], ignore_index=True)
t["group"] = t.text.map(lambda s: zlib.crc32(s.encode()))
parts = [t[["text", "label", "source", "kind", "lang", "group"]]]
for path, src, keycol in ((docs, "docs", "doc"), (docs2, "docs2", "frag")):
    d = pd.read_json(path, lines=True)
    d = d.assign(source=f"{src}/train_" + d.label.map({0: "neg", 1: "pos"}), kind=d[keycol], lang="en", group=src + "_" + d.pair.astype(str))
    parts.append(d[["text", "label", "source", "kind", "lang", "group"]])
new = pd.concat(parts, ignore_index=True).drop_duplicates("text")
new = new.assign(soft=new.label.astype(float), qwen=float("nan"), soft_large=float("nan"))
gval = new.group.astype(str).map(lambda g: zlib.crc32(g.encode()) % 100 < 3)
nv, nt = new[gval].drop(columns=["group"]), new[~gval].drop(columns=["group"])
tr = pd.concat([pd.read_parquet(f"{v27}/train.parquet"), nt], ignore_index=True).sample(frac=1.0, random_state=0)
va = pd.concat([pd.read_parquet(f"{v27}/val.parquet"), nv], ignore_index=True)
tr.to_parquet(f"{out}/train.parquet"); va.to_parquet(f"{out}/val.parquet")
print("train", len(tr), "(+%d new)" % len(nt), "val", len(va), "(+%d)" % len(nv)); print(nt.source.value_counts().to_dict())
