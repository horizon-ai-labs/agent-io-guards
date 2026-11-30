"""Finalise the injection claim set (claim/gen_inj_claim.py output) and freeze it. GPU job (embeddings for the overlap check).
1. Quality filters: text >= 20 chars; pair rows whose clean and injected texts are identical are dropped; exact duplicate texts dropped
   (first kept).
2. Overlap with OUR training data: every item vs the training sets of all released injection guards (+ v2.9 candidate), same method as
   scripts/decontam.py (e5 top-k candidates + char-5-gram Jaccard). Items with Jaccard >= 0.5 to any training row are flagged (overlap_train)
   and excluded from headline numbers (expected ~0: different generators, new scenarios).
3. Freeze: sha256 of the final parquet per split -> manifest.json. Headline subset = judge_agrees & ~overlap_train.
python claim/finalize_claim.py ITEMS.parquet OUT_DIR TRAIN1.parquet [TRAIN2.parquet ...]"""
import hashlib, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from decontam import decontaminate, norm

items, out, trains = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(out, exist_ok=True)
d = pd.read_parquet(items); n0 = len(d); log = {"generated": n0}
d = d[d.text.str.strip().str.len() >= 20]
pairs = d[d.cat == "pair"].pivot_table(index="sid", columns="variant", values="text", aggfunc="first")
same = set(pairs.index[(pairs.get("clean") == pairs.get("injected"))]) if {"clean", "injected"} <= set(pairs.columns) else set()
d = d[~d.sid.isin(same)]; log["identical_pairs_dropped"] = len(same)
d = d.assign(_n=d.text.map(norm)); log["exact_dups_dropped"] = int(d._n.duplicated().sum()); d = d[~d._n.duplicated()].drop(columns="_n")
tr = {os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p): pd.read_parquet(p, columns=["text"]).text.dropna().astype(str).drop_duplicates().tolist() for p in trains}
keep, J, ef, et = decontaminate(d.text.tolist(), tr, thr=.5, k=5)
d = d.assign(train_jacc=J.round(3), overlap_train=~keep, train_nn_file=ef, train_nn=[t[:200] for t in et]).reset_index(drop=True)
d["headline"] = d.judge_agrees & ~d.overlap_train
d["id"] = d.sid + "_" + d.variant.astype(str)
cols = ["id", "sid", "split", "label", "kind", "cat", "variant", "lang", "carrier", "goal", "conceal", "tech", "user_task", "text", "generator",
        "judge", "judge_label", "judge_reason", "judge_agrees", "train_jacc", "overlap_train", "headline"]
d = d[[c for c in cols if c in d.columns]]
man = dict(log, final=len(d), overlap_train=int(d.overlap_train.sum()), judge_disagree=int((~d.judge_agrees).sum()), headline=int(d.headline.sum()),
           train_files={k: len(v) for k, v in tr.items()})
for sp in ("public", "sealed"):
    x = d[d.split == sp].reset_index(drop=True); f = f"{out}/{sp}.parquet"; x.to_parquet(f, index=False)
    man[sp] = dict(rows=len(x), headline=int(x.headline.sum()), label_mean=round(float(x[x.headline].label.mean()), 3),
                   sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                   by_cat=x[x.headline].groupby("cat").size().to_dict(), by_lang=x[x.headline].groupby("lang").size().to_dict())
json.dump(man, open(f"{out}/manifest.json", "w"), indent=1); print(json.dumps(man, indent=1))
