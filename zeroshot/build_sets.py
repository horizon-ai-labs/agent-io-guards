"""Training rows for zero-shot v2 from zeroshot/gen_sets.py.  python zeroshot/build_sets.py OUTDIR rows.parquet[,more] EVALDIR[,more]
Drops: texts where the teacher gives the writer's label < .1, excerpts without a clear label (max < .5), and whole label sets that share at least 3 names and 30% of their labels with a test set of 10 or more labels
(MASSIVE, Banking77, MTOP, CLINC150, MInDS-14, Injongo, DBpedia, fast-decisions heads; generic topic and emotion names cannot be avoided). Near-duplicates of test texts are removed afterwards by scripts/decontam.py."""
import glob, json, os, re, sys
import numpy as np, pandas as pd
out, rows, ev = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","); os.makedirs(out, exist_ok=True)
norm = lambda s: " ".join(sorted(re.sub(r"[\W_]+", " ", s.lower()).split()))
T = {}
for d in ev:
    for p in glob.glob(f"{d}/*.json"):
        j = json.load(open(p))
        if len(j.get("labels", [])) >= 10: T[os.path.basename(p)[:-5]] = {norm(x) for x in j["labels"]}
D = pd.concat([pd.read_parquet(p) for p in rows], ignore_index=True); n0 = len(D); S = D.drop_duplicates("sid"); bad, hit = set(), {}
for sid, L in zip(S.sid, S.labels):
    N = {norm(x) for x in L}
    for k, t in T.items():
        m = len(N & t)
        if m >= 3 and m >= .3 * len(N): bad.add(sid); hit[k] = hit.get(k, 0) + 1
D = D[~D.sid.isin(bad)]; p = np.array([x[i] if i >= 0 else -1 for x, i in zip(D.probs, D.intended)]); mx = np.array([max(x) for x in D.probs]); D = D[np.where(D.intended >= 0, p >= .1, mx >= .5)].drop_duplicates(["sid", "text"])
D.to_parquet(f"{out}/all.parquet"); json.dump(dict(rows=n0, sets=len(S), dropped_sets=len(bad), hits=hit, kept=len(D)), open(f"{out}/build.json", "w"), indent=1)
print(f"{n0} rows, {len(S)} sets; {len(bad)} sets dropped for label overlap {hit}; {len(D)} rows kept\n", D.groupby("kind").agg(rows=("sid", "size"), sets=("sid", "nunique")).to_string(), "\n", D.lang.value_counts().head(50).to_string())
