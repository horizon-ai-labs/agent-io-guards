"""Real web passages for PII training: FineWeb-2 / FineWeb passages (ODC-BY) with phone numbers, e-mail or web addresses, long numbers or person names, and some without.
python pii/sel_real.py LABELLED.jsonl OUT.jsonl SEL.parquet [SEL.parquet ...]   (LABELLED = NER majority labels, used only to pick passages with names)
FineWeb replaced e-mail addresses by placeholders (email@example.com); these are replaced by invented addresses. The output is for training only, it is not published."""
import collections, json, random, re, sys
import pandas as pd
rng = random.Random(0); lab, out, *src = sys.argv[1:]
d = pd.concat([pd.read_parquet(p) for p in src]).drop_duplicates("pid"); d = d[d.text.str.len().between(40, 3000)]
per = set()
for l in open(lab):
    r = json.loads(l)
    if any(v[2] == "PER" and v[3] >= .5 for v in r["votes"]):
        per.add(r["pid"])
g = {"mail": d.text.str.contains("@"), "phone": d.text.str.contains(r"(?:\+|\b0)\d[\d ()./-]{7,}\d"), "num": d.text.str.contains(r"\b[A-Z]{0,3}\d{7,}\b"), "url": d.text.str.contains(r"https?://|www\."),
     "person": d.pid.isin(per)}
CAP = dict(mail=5000, phone=11000, num=5000, url=4000, person=11000, any=4000); used, rows = set(), []
WORDS = [w.lower() for t in d.text.sample(3000, random_state=0) for w in re.findall(r"\b[A-Z][a-z]{3,8}\b", t)]
DOM = ["gmail.com"] * 5 + ["outlook.com", "yahoo.com", "hotmail.com", "icloud.com", "proton.me", "gmx.de", "web.de", "orange.fr", "mail.ru", "yandex.ru", "naver.com", "qq.com", "163.com", "wp.pl", "libero.it", "uol.com.br"]


def mail():
    a, b = rng.choice(WORDS), rng.choice(WORDS)
    u = rng.choice([f"{a}.{b}", f"{a}{b}", f"{a[0]}.{b}", f"{a}_{b}", f"{a}{rng.randint(1, 99)}", a, "info", "office", "contact", f"{b}.{a[0]}{rng.randint(1, 999)}"])
    return u + "@" + (rng.choice(DOM) if rng.random() < .5 and u not in ("info", "office", "contact") else rng.choice(WORDS) + rng.choice(["", "", "-" + rng.choice(WORDS)]) + rng.choice([".com", ".com", ".org", ".net", ".de", ".fr", ".es", ".it", ".nl", ".pl", ".co.uk", ".com.br", ".ru", ".in", ".jp"]))


C = collections.Counter()
for k, cap in CAP.items():
    x = d[g[k]] if k in g else d; x = x[~x.pid.isin(used)].sample(frac=1, random_state=0); x = x.assign(r=x.groupby("lang").cumcount()).sort_values("r", kind="stable").head(cap)   # round robin over the languages
    used |= set(x.pid); C[k] = len(x)
    rows += [dict(id=f"fw-{r.pid}", text=re.sub(r"[\w.+-]+@example\.(?:com|org|net)|\[email protected\]", lambda _: mail(), r.text), lang=r.lang, pick=k) for r in x.itertuples()]
rng.shuffle(rows)
with open(out, "w") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(dict(C), len(rows), "langs", len({r["lang"] for r in rows}), "chars", sum(len(r["text"]) for r in rows))
