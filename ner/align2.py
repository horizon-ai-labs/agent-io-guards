"""Alignment of entity strings to the text, second version: strings the teacher changed (nominative instead of the inflected form, other case,
quotes or spacing) are found by a word-by-word prefix match instead of being dropped.   align2(text, ents) -> [[start, end, type], ...]
Offline check on saved samples (ner/teacher_vote.py eval):  python ner/align2.py VOTE_DEV.json ner/uner/dev N"""
import re, unicodedata
from teacher_ner import TYPES, align
WORD = re.compile(r"\w+(?:[-'’.&/]\w+)*")
fold = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def same(a, b):
    if a == b:
        return True
    m = max(len(a), len(b)); p = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return p >= 3 and p >= .6 * m and m - p <= 4


def align2(text, ents, stat=None):
    out = align(text, ents); taken = [(a, b) for a, b, _ in out]; W = None
    for e in ents:
        if not (isinstance(e, dict) and isinstance(e.get("text"), str) and e.get("type") in TYPES) or not e["text"].strip() or e["text"].strip() in text:
            continue
        q = [fold(w) for w in WORD.findall(e["text"])]; hit = False
        if W is None:
            W = [(m.start(), m.end(), fold(m.group())) for m in WORD.finditer(text)]
        for i in range(len(W) - len(q) + 1 if q else 0):
            if all(same(x, w[2]) for x, w in zip(q, W[i:i + len(q)])):
                hit = True; a, b = W[i][0], W[i + len(q) - 1][1]
                if not any(a < y and b > x for x, y in taken):
                    out.append([a, b, e["type"]]); taken.append((a, b))
        if stat is not None:
            stat["fuzzy" if hit else "lost"] = stat.get("fuzzy" if hit else "lost", 0) + 1
            stat.setdefault("ex", []).append((hit, e["text"], text[:80])) if len(stat.get("ex", [])) < 40 else None
    if stat is not None:
        stat["n"] = stat.get("n", 0) + len(ents)
    return sorted(out)


if __name__ == "__main__":
    import json, os, sys
    os.environ.setdefault("OPENROUTER_API_KEY", "unused"); os.environ.setdefault("OPENROUTER_BASE_URL", "unused")
    import numpy as np
    from or_teacher import f1s, load
    from teacher_vote import vote
    R = load(sys.argv[2], int(sys.argv[3])); mean = lambda P: round(float(np.mean(list(f1s(R, P).values()))), 4)
    for mode, r in json.load(open(sys.argv[1])).items():
        for name, fn in (("align", align), ("align2", lambda t, e: align2(t, e, st))):
            st = {}; S = [[None if e is None else fn(x[1], e) for e in s] for x, s in zip(R, r["raw"])]
            print(mode, name, "single", [mean([s[i] for s in S]) for i in range(len(S[0]))], "vote", {t: mean([vote(s, t) for s in S]) for t in (.2, .3, .5, .7)},
                  {k: v for k, v in st.items() if k != "ex"}, flush=True)
        print(st["ex"][:25])
