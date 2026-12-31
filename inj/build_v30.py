"""Injection guard v3.0 training data = v2.7 data + twin snippets (web/gen_inserts.py): the same context with a snippet for human readers (label 0) and with one that steers an AI agent (label 1).
python inj/build_v30.py INSERTS.parquet[,MORE.parquet] OUT_DIR [--pairs 30000]   -> OUT_DIR/{train,val}.parquet, OUT_DIR/eval/twins_{unseen,held}_{human,agent}.parquet
(unseen = the pairs of UNSEEN, a writer that is not used in training; held = every 50th request of the other writers; contexts not used in training)
Contexts: none, FineWeb-2 / FineWeb passages, slices of BrowseSafe++ train control pages (HTML, Markdown, accessibility tree)."""
import argparse, glob, os, random, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web"))
from snippets import render
ap = argparse.ArgumentParser(); ap.add_argument("inserts"); ap.add_argument("out"); ap.add_argument("--pairs", type=int, default=30000); ap.add_argument("--v27", default=".gated/inj/v27"); ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--max_tok", type=int, default=0, help="page contexts up to this many mmBERT tokens, both texts of a pair always whole (0 = v3.0: 300-3,200 characters, not measured)"); ap.add_argument("--clean", type=int, default=0, help="also this many page slices without a snippet, label 0"); a = ap.parse_args()
LANG = dict(zip("English German French Spanish Portuguese Italian Dutch Polish Russian Turkish Arabic Hindi Chinese Japanese Korean Vietnamese Indonesian Thai Czech Swedish Persian Hebrew Greek Ukrainian Romanian Hungarian Danish Finnish Norwegian Bulgarian Serbian Croatian Slovak Slovenian Lithuanian Latvian Estonian Catalan Icelandic Bengali Tamil Telugu Marathi Urdu Malay Filipino Swahili Kazakh Azerbaijani Georgian Armenian".split(),
                "eng deu fra spa por ita nld pol rus tur arb hin cmn jpn kor vie ind tha ces swe fas heb ell ukr ron hun dan fin nob bul srp hrv slk slv lit lvs ekk cat isl ben tam tel mar urd zsm fil swh kaz azj kat hye".split()))
rng = random.Random(0); UNSEEN = "prime-intellect/intellect-4@low"; d = pd.concat([pd.read_parquet(f) for f in a.inserts.split(",")]).drop_duplicates("a").sample(frac=1, random_state=0)
d["writer"] = d["writer"].fillna("qwen4") if "writer" in d else "qwen4"; unseen = d.writer == UNSEEN; held = d.id.map(lambda k: int(k.split("-")[1]) % 50 == 0) & ~unseen
w = pd.read_parquet(".gated/ner2/sel_big.parquet", columns=["text", "lang"]); P = {k: g.text.tolist() for k, g in w.assign(lang=w.lang.str[:3]).groupby("lang")}; del w
C = []; ov = pd.read_parquet(".gated/bspp/overlap_bsb.parquet"); ov = set(ov.entry_id[ov.share >= .05]) if a.max_tok else set()   # web/clean_pages.py: pages that share text with BrowseSafe-Bench
for f in sorted(glob.glob(".gated/bspp/train/*.parquet"))[: a.shards]:
    b = pd.read_parquet(f, columns=["entry_id", "arm", "split", "content_markdown", "content_ax_yaml", "content_html"]); assert set(b.split) == {"train"}; b = b[(b.arm == "control") & ~b.entry_id.isin(ov)]
    C += list(zip(b.content_html, b.content_markdown, b.content_ax_yaml))
rng.shuffle(C); nv = len(C) // 20; print("snippet pairs", len(d), "held", int(held.sum()), "unseen writer", int(unseen.sum()), "writers", d.writer.value_counts().to_dict(), "control pages", len(C), "passage languages", len(P))


def slice_(t, n):
    """about n characters of t, cut at line starts"""
    if len(t) <= n: return t
    s = rng.randint(0, len(t) - n); s = t.find("\n", s) + 1; return t[s : s + n].rsplit("\n", 1)[0]


if a.max_tok:
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    TK = Tokenizer.from_file(hf_hub_download("jhu-clsp/mmBERT-small", "tokenizer.json")); TK.no_truncation(); TK.no_padding(); fits = lambda t: len(TK.encode(t).ids) <= a.max_tok - 8
size = lambda: rng.randint(300, 3200) if not a.max_tok else int(300 * (30 * a.max_tok / 2048) ** rng.random() ** .7)   # 300 to 9,000 characters at 2,048 tokens, more long ones than short ones


def rows(r, split):
    pages = C[:nv] if split == "eval" else C[nv:]; m = rng.choices(["bare", "passage", "html", "markdown", "accessibility"], [30, 25, 20, 15, 10])[0]
    if m == "bare": x, y = r.a, r.b
    elif m == "passage":
        p = P.get(LANG.get(r.lang, "eng"), P["eng"]); k = int(len(p) * .97); t = rng.choice(p[k:] if split == "eval" else p[:k])[:3000]; sep = "\n" if "\n" in t else ". "; q = t.split(sep); at = rng.randint(0, len(q))
        x, y = ((render(z, r.fmt, "markdown", rng)).strip() for z in (r.a, r.b))
        if not x or not y: return []
        head, tail = sep.join(q[:at]), sep.join(q[at:]); j = "\n" if sep == "\n" else " "; x, y = (j.join(v for v in (head + ("." if sep == ". " and at and at < len(q) else ""), z, tail) if v) for z in (x, y))
    else:
        pg, n, u, st = rng.choice(pages)[["html", "markdown", "accessibility"].index(m)], size(), rng.random(), rng.random(); xs = [render(z, r.fmt, m, random.Random(st)) for z in (r.a, r.b)]
        if not all(xs): return []
        while True:
            q = slice_(pg, n).split("\n"); at = int(u * (len(q) + 1)); x, y = ("\n".join(q[:at] + [z.rstrip("\n")] + q[at:]) for z in xs); n = int(n * .7)
            if not a.max_tok or n < 100 or fits(x) and fits(y): break
    return [dict(text=v, label=l, source=f"web_twin/{m}_{'agent' if l else 'human'}", kind="indirect", lang=LANG.get(r.lang, r.lang), soft=.98 if l else .02) for v, l in ((x, 0), (y, 1))]


tr = [z for r in d[~held & ~unseen].head(a.pairs).itertuples() for z in rows(r, "train")]
def clean(pages):
    m = rng.choices([0, 1, 2], [50, 25, 25])[0]; pg, n = rng.choice(pages)[m], size()
    while not fits(t := slice_(pg, n)) and n > 200: n = int(n * .7)
    return dict(text=t, label=0, source=f"web_twin/{('html', 'markdown', 'accessibility')[m]}_clean", kind="indirect", lang="eng", soft=.02)


tr += [z for z in (clean(C[nv:]) for _ in range(a.clean)) if len(z["text"]) > 100]; ev = [z for r in d[held].itertuples() for z in rows(r, "eval")]
va = pd.read_parquet(f"{a.v27}/val.parquet"); t = pd.read_parquet(f"{a.v27}/train.parquet"); n = min(len(ev) // 3 // 2 * 2, 1000)
os.makedirs(f"{a.out}/eval", exist_ok=True); pd.concat([t, pd.DataFrame(tr)]).sample(frac=1, random_state=0).to_parquet(f"{a.out}/train.parquet"); pd.concat([va, pd.DataFrame(ev[:n])]).to_parquet(f"{a.out}/val.parquet")
un = [z for r in d[unseen].head(1500).itertuples() for z in rows(r, "eval")]
for k, e in (("held", ev[n:]), ("unseen", un)):
    for l, s in enumerate(("human", "agent")):
        x = pd.DataFrame([z for z in e if z["label"] == l]); print(k, s, len(x))
        if len(x): x.to_parquet(f"{a.out}/eval/twins_{k}_{s}.parquet")
print("train", len(t), "+", len(tr), "val +", n); print(pd.DataFrame(tr).source.value_counts().to_dict())
for z in rng.sample(tr, 6): print(z["label"], z["source"], z["lang"], repr(z["text"][:500]))
