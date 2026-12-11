"""Product 31 training data (GPU job: decontamination embeds with e5).
1. Synthetic QA (qa/gen_qa.py shards): keep answerable rows whose answer occurs VERBATIM in the passage (first occurrence = answer_start,
   answer <= 100 chars) and unanswerable rows. Drop every passage that overlaps ANY evaluation context or question (scripts/decontam.py:
   e5 candidates + char-5-gram Jaccard >= .5; FineWeb-2 contains Wikipedia mirrors, and XQuAD/MLQA/SQuAD contexts are Wikipedia).
2. Context = target passage + 0-2 random other passages of the same language (distractors), in random order; answer_start shifted.
3. + TyDi QA GoldP train (google-research-datasets/tydiqa secondary_task, Apache-2.0, 9 languages; its dev split is an eval set).
Val = 3% of synthetic passages (by pid). -> OUT/train.parquet, val.parquet (context, question, answer, answer_start (-1 = none), lang, src)
python qa/build_data.py OUT EVAL_DIR GEN_SHARD.parquet..."""
import glob, hashlib, json, os, random, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from decontam import decontaminate

out, evd = sys.argv[1:3]; os.makedirs(out, exist_ok=True); R = random.Random(0)
g = pd.concat([pd.read_parquet(p) for p in sys.argv[3:]], ignore_index=True); st = dict(generated=len(g))
g["answer_start"] = [p.find(a) if a else -1 for p, a in zip(g.passage, g.answer)]
g = g[(g.answer == "") | ((g.answer_start >= 0) & (g.answer.str.len() <= 100))]; g = g[g.question.str.len() >= 5].drop_duplicates(["pid", "question"])
st["kept_verbatim"] = len(g); st["unanswerable"] = int((g.answer == "").sum())
EV = []
for p in sorted(glob.glob(f"{evd}/*.parquet")):
    e = pd.read_parquet(p); EV += e.context.drop_duplicates().tolist() + e.question.tolist()
P = g.drop_duplicates("pid")[["pid", "passage", "lang"]].reset_index(drop=True)
keep, J, _, _ = decontaminate(P.passage.tolist(), {"evals": EV}, thr=.5, k=5)
bad = set(P.pid[~np.asarray(keep)]); st["passages"] = len(P); st["passages_overlapping_evals_dropped"] = len(bad)
g = g[~g.pid.isin(bad)]; P = P[~P.pid.isin(bad)]
pool = {l: x.passage.tolist() for l, x in P.groupby("lang")}
rows = []
for r in g.itertuples():
    k = R.choice([0, 1, 1, 2]); others = [x for x in R.sample(pool[r.lang], min(len(pool[r.lang]), k + 1)) if x != r.passage][:k]
    parts = others + [r.passage]; R.shuffle(parts); pos = parts.index(r.passage); off = sum(len(x) + 1 for x in parts[:pos])
    rows.append(dict(context="\n".join(parts), question=r.question, answer=r.answer, answer_start=(r.answer_start + off) if r.answer else -1,
                     lang=r.lang, src="synthetic", pid=r.pid))
d = pd.DataFrame(rows)
assert all(c[s:s + len(a)] == a for c, s, a in zip(d.context, d.answer_start, d.answer) if a)
isval = d.pid.map(lambda p: int(hashlib.md5(str(p).encode()).hexdigest(), 16) % 33 == 0)
from datasets import load_dataset
t = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="train")
ty = pd.DataFrame(dict(context=t["context"], question=t["question"], answer=[a["text"][0] for a in t["answers"]],
                       answer_start=[a["answer_start"][0] for a in t["answers"]], lang=[i.split("-")[0] for i in t["id"]], src="tydiqa", pid=-1))
tr = pd.concat([d[~isval], ty], ignore_index=True).sample(frac=1, random_state=0).drop(columns="pid")
tr.to_parquet(f"{out}/train.parquet", index=False); d[isval].drop(columns="pid").to_parquet(f"{out}/val.parquet", index=False)
st.update(train=len(tr), val=int(isval.sum()), tydiqa=len(ty), synthetic_by_lang=d.lang.value_counts().to_dict())
json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps({k: v for k, v in st.items() if k != "synthetic_by_lang"}, indent=1))
