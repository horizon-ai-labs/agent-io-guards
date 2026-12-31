"""NER training data, second build.   AUG=0|1 python ner/build_ner2.py OUT LABEL.jsonl [LABEL.jsonl ...]   (CPU job)
Input rows: {pid, text, lang, ents} (ner/teacher_ner.py) or {pid, text, lang, k, votes} (ner/teacher_vote.py; majority vote).
1. Decontamination against ner/evals and ner/uner (dev and test): letters/digits only, lowercase; a passage is dropped when it contains at
   least half of the 20-character shingles of an evaluation sentence (sentences of 25+ characters).
2. AUG=1 adds to every passage its sentences as separate rows, and for two thirds of the passages with the punctuation split off by spaces,
   the form of tokenised corpora ("He left Paris ." instead of "He left Paris."). Scripts without spaces keep their text.
-> OUT/{train,val}.parquet (text, spans_json, source = fw_<lang>); val = 2% of passages, never augmented; OUT/stats.json"""
import collections, glob, hashlib, json, multiprocessing as mp, os, random, re, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); G = 20
alnum = lambda s: "".join(c for c in s.lower() if c.isalnum())
END = re.compile(r"(?:(?<=[.!?؟।…][\"'»”’)])|(?<=[.!?؟।…]))\s+|(?<=[。！？])|\n+")
CLOSE, OPEN, CLIT = re.compile(r"(?<=\S)([.,!?;:)\]»”\"'؟،।…%]+)(?=\s|$|[.,!?;:)\]»”\"'])"), re.compile(r"(?:(?<=\s)|^)([(\[\"'«“„¿¡]+)(?=\w)"), re.compile(r"(?<=\w)(?=['’]s\b)")
NOSPACE = {"cmn_Hani", "jpn_Jpan", "tha_Thai"}


def sentences(t, sp):
    cuts = [0] + [m.end() for m in END.finditer(t)] + [len(t)]
    cuts = [c for c in cuts if not any(a < c < b for a, b, _ in sp)]
    for a, b in zip(cuts, cuts[1:]):
        s = t[a:b]; l = len(s) - len(s.lstrip()); s = s.strip(); a += l
        if len(s) >= 15:
            yield s, [[x - a, min(y, a + len(s)) - a, k] for x, y, k in sp if a <= x < a + len(s)]


def tokenised(t, sp):
    ins = {m.start() for m in CLOSE.finditer(t)} | {m.end() for m in OPEN.finditer(t)} | {m.start() for m in CLIT.finditer(t)}
    ins = sorted(i for i in ins if 0 < i < len(t) and not t[i - 1].isspace() and not t[i].isspace()); out, new, j = [], [0] * (len(t) + 1), 0
    for i, c in enumerate(t):
        if j < len(ins) and ins[j] == i:
            out.append(" "); j += 1
        new[i] = len(out); out.append(c)
    return "".join(out), [[new[a], new[b - 1] + 1, k] for a, b, k in sp]


def init(idx, need):
    global IDX, NEED
    IDX, NEED = idx, need


def overlaps(t):
    s = alnum(t); c = collections.Counter(e for i in {hash(s[i:i + G]) for i in range(len(s) - G + 1)} if i in IDX for e in IDX[i])
    return any(n >= NEED[e] for e, n in c.items())


if __name__ == "__main__":
    from teacher_vote import vote_from_counts
    out, files, aug = sys.argv[1], sys.argv[2:], os.environ.get("AUG", "1") == "1"; os.makedirs(out, exist_ok=True)
    ev = {alnum(" ".join(t)) for p in glob.glob(f"{H}/evals/*.parquet") + glob.glob(f"{H}/uner/*/*.parquet") for t in pd.read_parquet(p, columns=["tokens"]).tokens}
    ev = sorted(e for e in ev if len(e) >= 25); idx, need = collections.defaultdict(list), []
    for n, e in enumerate(ev):
        g = {hash(e[i:i + G]) for i in range(len(e) - G + 1)}; need.append(max(1, len(g) / 2))
        for x in g:
            idx[x].append(n)
    rows = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); rows[f"{os.path.basename(f).split('_')[0]}{r['pid']}" if "news" in f else str(r["pid"])] = r
    keys = sorted(rows); print("rows", len(keys), "eval sentences", len(ev), flush=True)
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 8)), init, (dict(idx), need)) as p:
        bad = p.map(overlaps, [rows[k]["text"] for k in keys], chunksize=500)
    st = dict(n_in=len(keys), eval_sentences=len(ev), removed_eval_overlap=sum(bad)); R = random.Random(0); T, V = [], []
    for k, b in zip(keys, bad):
        if b:
            continue
        r = rows[k]; sp = r["ents"] if "ents" in r else vote_from_counts(r["votes"], r["k"]); t, src = r["text"], "fw_" + r["lang"]
        if int(hashlib.md5(k.encode()).hexdigest(), 16) % 50 == 0:
            V.append((t, sp, src)); continue
        T.append((t, sp, src))
        if aug:
            tk = r["lang"] not in NOSPACE and R.random() < 2 / 3
            T += [(*(tokenised(s, x) if tk else (s, x)), src) for s, x in sentences(t, sp)]
    R.shuffle(T); st.update(train=len(T), val=len(V), entities=collections.Counter(x[2] for _, sp, _ in T for x in sp), n_lang=len({s for *_, s in T}))
    for n, d in (("train", T), ("val", V)):
        pd.DataFrame(dict(text=[t for t, _, _ in d], spans_json=[json.dumps(s) for _, s, _ in d], source=[s for *_, s in d])).to_parquet(f"{out}/{n}.parquet", index=False)
    json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(st))
