"""Merge the labels of several teachers into one weighted vote per passage (CPU).
python ner/combine_labels.py PASSAGES.parquet OUT.jsonl MIN_WEIGHT  VOTES.jsonl...  WEIGHT=RAW.jsonl...
VOTES: ner/teacher_vote.py rows {pid, k, votes}, one teacher with k samples, weight 1 in total; RAW: ner/or_label.py rows {pid, raw}, strings aligned
with ner/align2.py, one vote of the given weight. Passages with less than MIN_WEIGHT teachers are left out.
-> {pid, text, lang, k: total weight, votes: [[start, end, type, weight], ...]} for ner/build_ner2.py (spans with more than half of the weight)"""
import collections, json, sys
import pandas as pd
from align2 import align2
src, out, need = sys.argv[1], sys.argv[2], float(sys.argv[3]); P = pd.read_parquet(src).set_index("pid"); T = P.text.to_dict()
C, W, st = collections.defaultdict(collections.Counter), collections.Counter(), {}
for a in sys.argv[4:]:
    w, _, f = a.rpartition("="); w = float(w or 1)
    for l in open(f):
        if not l.endswith("}\n"):
            continue
        r = json.loads(l); p = r["pid"]
        if p not in T:
            continue
        for *e, n in r["votes"] if "votes" in r else [[*e, 1] for e in align2(T[p], r["raw"], st)]:
            C[p][tuple(e)] += w * n / r.get("k", 1)
        W[p] += w
n = 0
with open(out, "w") as f:
    for p, lang in P.lang.items():
        if W[p] >= need:
            n += 1; f.write(json.dumps(dict(pid=int(p), text=T[p], lang=lang, k=W[p], votes=sorted([*e, round(x, 4)] for e, x in C[p].items())), ensure_ascii=False) + "\n")
print("written", n, "of", len(P), "teachers per passage", collections.Counter(W[p] for p in T), {k: v for k, v in st.items() if k != "ex"})
