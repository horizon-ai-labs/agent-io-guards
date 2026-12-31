"""PII v2 training data: three-teacher majority on synthetic documents and real passages + a part of the v0 data.
python pii/build_pii_v4.py OUT_DIR JOB_DIR [JOB_DIR ...] [--v0 DIR --v0_n 150000 --real_jsonl .gated/pii4/real.jsonl]
JOB_DIR = output of pii/run_pii4_label.sh (syn.jsonl, syn/<teacher>.jsonl, real/<teacher>.jsonl). -> OUT_DIR/{train,val}.parquet (text, spans_json, source, lang, split), stats on stdout.
A character is kept when 2 of the 3 teachers mark it (documents with fewer than 3 answers are dropped); its type is the one most teachers give, ties go to the writer's mark, then to the first teacher."""
import argparse, collections, glob, json, os, random, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from or_pii import TYPES, align_pii
LEAK = re.compile(r"[\[({<⟨〈【]\s*(?:%s)\s*:" % "|".join(TYPES))   # a writer's mark in the wrong brackets
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("jobs", nargs="+"); ap.add_argument("--v0", default=""); ap.add_argument("--v0_n", type=int, default=150000)
ap.add_argument("--real_jsonl", default=".gated/pii4/real.jsonl"); ap.add_argument("--n_val", type=int, default=2000)
ap.add_argument("--short", type=int, default=0, help="add N single sentences or lines cut from the new documents, and every v0 row under 160 characters"); ap.add_argument("--org_ignore", action="store_true", help="no loss on ORGANIZATION in the new documents: the teachers mark every organisation, v0 only those linked to a person"); a = ap.parse_args()
T = ["thinkingmachines_inkling-2-small@low", "z-ai_glm-5.3-flash@low", "deepseek_deepseek-v4.1-flash"]; EDGE = " \t\n\r,;:\"'`()[]{}<>|*"
C = collections.Counter(); agree = collections.defaultdict(list)


def vote(text, L, writer):
    n = len(text); own = [[None] * n for _ in L]; w = [None] * n
    for o, sp in zip(own + [w], [*L, writer or []]):
        for s, e, t in sp:
            o[s:e] = [t] * (min(e, n) - s)
    lab = []
    for i in range(n):
        v = [o[i] for o in own if o[i]]
        if len(v) < 2:
            lab.append(None); continue
        c = collections.Counter(v); top = max(c.values()); best = [t for t in v if c[t] == top]; lab.append(w[i] if w[i] in best else best[0])
    starts = collections.Counter(s for sp in L for s, _, _ in sp); out, i = [], 0
    while i < n:
        if lab[i] is None:
            i += 1; continue
        j = i + 1
        while j < n and lab[j] == lab[i] and starts[j] < 2:
            j += 1
        s, e = i, j
        while s < e and text[s] in EDGE and not (text[s] in "([{" and lab[i] in ("PHONE", "SECRET", "PASSWORD")): s += 1
        while e > s and text[e - 1] in EDGE and lab[i] not in ("SECRET", "PASSWORD"): e -= 1
        if e - s > 1 or (e > s and any(x[0] == s and x[1] == e for sp in L for x in sp)):
            out.append([s, e, lab[i]])
        i = j
    return out


def load(d):
    D = {}
    for k, m in enumerate(T):
        p = f"{d}/{m}.jsonl"
        for l in open(p) if os.path.exists(p) else []:
            if l.endswith("}\n"):
                r = json.loads(l); D.setdefault(r["id"], {})[k] = r["ents"]
    return D


MAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def mails(t, sp):
    """--short: the teachers leave a few percent of the e-mail addresses unmarked"""
    return sorted(sp + [[*m.span(), "EMAIL"] for m in MAIL.finditer(t) if not any(s < m.end() and e > m.start() for s, e, _ in sp)]) if a.short else sp


CUT = re.compile(r"\n+|(?<=[.!?;])\s+|(?<=[。！？।؟])\s*")


def pieces(t, sp):
    """-> (text, spans) of the lines and sentences of 12 to 160 characters; no cut goes through a span"""
    cuts = [0, *(m.end() for m in CUT.finditer(t) if not any(s < m.end() and e > m.start() for s, e, _ in sp)), len(t)]
    for a_, b_ in zip(cuts, cuts[1:]):
        x = t[a_:b_]; k = a_ + len(x) - len(x.lstrip()); x = x.strip()
        if 12 <= len(x) <= 160: yield x, [[s - k, e - k, l] for s, e, l in sp if s >= k and e <= k + len(x)]


def short(df, n, share=.75):
    """n pieces, one per document and round, a given share of them with marked values"""
    rng, P = random.Random(0), {True: [], False: []}
    for z in df.itertuples():
        for x, sp in pieces(z.text, json.loads(z.spans_json)): P[bool(sp)].append(dict(text=x, spans_json=json.dumps(sp), source=z.source + "_short", lang=z.lang, split="train"))
    print("pieces with / without values", len(P[True]), len(P[False])); out = [y for k, m in ((True, int(n * share)), (False, n - int(n * share))) for y in rng.sample(P[k], min(m, len(P[k])))]
    return pd.DataFrame(out).drop_duplicates("text")


rows, seen = [], set()
for job in a.jobs:
    for kind, src in (("syn", f"{job}/syn.jsonl"), ("real", a.real_jsonl)):
        lab = load(f"{job}/{kind}")
        for r in map(json.loads, open(src)) if lab else []:
            t = r["text"][:4000]; x = lab.get(r["id"], {})
            if len(x) < len(T) or t in seen or (kind == "syn" and LEAK.search(t)):
                C[kind, "dropped"] += 1; continue
            seen.add(t); L = [align_pii(t, x[k]) for k in range(len(T))]; sp = mails(t, vote(t, L, r.get("spans"))); writer = r["id"].rsplit("-", 3)[0] if kind == "syn" else "fineweb"
            m = [{c for s, e, _ in y for c in range(s, e)} for y in L]; u = set().union(*m)
            agree[writer].append(len({c for c in u if sum(c in y for y in m) == 3}) / len(u) if u else 1.0)
            rows.append(dict(text=t, spans_json=json.dumps(sp), source=f"v4_{writer}", lang=r["lang"], split="train")); C[kind, "kept"] += 1; C[kind, "empty"] += not sp
random.Random(0).shuffle(rows); d = pd.DataFrame(rows); val, d = d.iloc[:a.n_val], d.iloc[a.n_val:]
print(dict(C)); print("share of characters marked by all three teachers:", {k: round(sum(v) / len(v), 3) for k, v in agree.items()})
print("types", collections.Counter(t for s in d.spans_json for _, _, t in json.loads(s)).most_common()); print(d.groupby("source").size().to_dict(), "langs", d.lang.nunique())
if a.short:
    os.makedirs(f"{a.out}/dev/eval", exist_ok=True); e = short(val, 3000, 1.0); e = e[~e.spans_json.str.contains("ORGANIZATION")]; e.to_parquet(f"{a.out}/dev/eval/short.parquet"); print("short dev", len(e)); d = pd.concat([d, short(d, a.short)])
if a.org_ignore: d["spans_json"] = d.spans_json.str.replace('"ORGANIZATION"', '"_"'); val = val[~val.spans_json.str.contains("ORGANIZATION")]
if a.v0 and a.v0_n:
    v = pd.read_parquet(f"{a.v0}/train.parquet"); w = v[v.text.str.len() < 160] if a.short else v[:0]; v = v.groupby("source", group_keys=False).sample(frac=min(1, a.v0_n / len(v)), random_state=0); v = pd.concat([v, w]).drop_duplicates("text"); d = pd.concat([d, v]); print("v0 rows", len(v))
os.makedirs(a.out, exist_ok=True); d = d.sample(frac=1, random_state=0); d.to_parquet(f"{a.out}/train.parquet"); val.to_parquet(f"{a.out}/val.parquet"); print("train", len(d), "val", len(val))
