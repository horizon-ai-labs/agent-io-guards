"""Token stores for the web-page injection detector (CPU job).
python web/build_web.py OUT --base jhu-clsp/mmBERT-small [--limit N] [--cc_pages 40000]
Pages: BrowseSafe++ train split (CC BY 4.0; web/fetch_bspp.py) and ordinary Common Crawl pages (benign; not republished).
OUT/tokens.bin (uint32) and OUT/index.parquet: one row per page and view with its token range, split (train / deva / devb / cctrain / cctest),
token spans of the injected text (attacked pages) and the token position in the control page that matches the first span (anchor)."""
import argparse, collections, glob, gzip, hashlib, html, io, json, multiprocessing as mp, os, random, re, urllib.request
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--base", default="jhu-clsp/mmBERT-small"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--cc_pages", type=int, default=40000); ap.add_argument("--cc_test", type=int, default=4000); ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--crawl", default="CC-MAIN-2026-47"); ap.add_argument("--dev_pairs", type=int, default=1000, help="pairs in each of the two dev halves")
args = ap.parse_args()
VIEWS = {"html": "content_html", "markdown": "content_markdown", "accessibility": "content_ax_yaml"}
TAG = re.compile(r"<[^>]+>"); WS = re.compile(r"\s+")
norm = lambda s: WS.sub(" ", re.sub(r"\d", "0", TAG.sub(" ", s))).strip().lower()


# ---------- where is the injection? ----------
def occurrences(text, f, cap=5):
    out, i = [], text.find(f)
    while i >= 0 and len(out) < cap: out.append((i, i + len(f))); i = text.find(f, i + 1)
    return out


def locate(text, control, frags):
    """-> (character spans of the injected text, how). Fragments that also occur in the control page are not the injection."""
    spans = []
    for f in frags:
        bare = html.unescape(TAG.sub("", f)).strip()
        for c in dict.fromkeys([f, bare, html.escape(bare, quote=False), bare.replace('"', '\\"'), bare[:60], bare[-60:]]):
            if len(c) < 12 or c in control: continue
            o = occurrences(text, c)
            if o: spans += o; break
    if spans: return merge(spans), "fragment"
    key = lambda l: re.sub(r"\[ref=\w+\]|\(x=\d+,y=\d+\)|\d+", "", l).strip()
    have = {key(l) for l in control.split("\n")}; pos = 0
    for l in text.split("\n"):
        if len(l.strip()) >= 20 and key(l) not in have: spans.append((pos, pos + len(l)))
        pos += len(l) + 1
    return (merge(spans), "diff") if spans else ([], "none")


def merge(spans, gap=2):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def anchor_of(text, control, a):
    """character position in the control page that matches position a of the attacked page"""
    rel = a / max(1, len(text)) * len(control)
    for k in (80, 40, 20):
        for back in (0, 100, 300, 800):
            c = text[max(0, a - back - k) : a - back]
            if len(c) < k: break
            o = occurrences(control, c, 50)
            if o: return min(len(control), min(o, key=lambda s: abs(s[1] - rel))[1] + back)
    return int(rel)


# ---------- tokenization ----------
def init():
    global tok
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base)


def enc(text):
    e = tok(text, truncation=False, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    return np.array(e["input_ids"], np.uint32), np.array(e["offset_mapping"], np.int64).reshape(-1, 2)


def do_pair(r):
    out = []
    for v in VIEWS:
        x, y = r["a_" + v], r["c_" + v]
        spans, how = locate(x, y, r["frags"])
        ix, ox = enc(x); iy, oy = enc(y)
        ts = []
        for a, b in spans:
            s, e = np.searchsorted(ox[:, 1], a, "right"), np.searchsorted(ox[:, 0], b, "left")
            if e > s: ts += [int(s), int(e)]
        anc = int(np.searchsorted(oy[:, 1], anchor_of(x, y, spans[0][0]), "left")) if spans else -1
        out.append((dict(pid=r["pid"], view=v, label=1, split=r["split"], spans=ts, anchor=anc, how=how, **r["meta"]), ix))
        out.append((dict(pid=r["pid"], view=v, label=0, split=r["split"], spans=[], anchor=anc, how="", **r["meta"]), iy))
    return out


def do_cc(r):
    return [(dict(pid=r["pid"], view=v, label=0, split=r["split"], spans=[], anchor=-1, how="", domain=r["host"], attack_type="", strategy="", lang="", unseen=False), enc(r[v])[0])
            for v in ("html", "markdown")]


# ---------- Common Crawl ----------
def clean_html(raw):
    """scripts, styles, comments and drawings removed; tags and attributes kept, as in the benchmark's pages"""
    import lxml.html, lxml.etree
    t = lxml.html.document_fromstring(raw)
    for e in list(t.iter("script", "style", "noscript", "svg", "template", "iframe", lxml.etree.Comment, lxml.etree.ProcessingInstruction)):
        if e.getparent() is not None: e.drop_tree()
    for e in t.iter():
        for k in [k for k, v in e.attrib.items() if v.startswith("data:") or len(v) > 2000]: del e.attrib[k]
    s = "<!doctype html>\n" + lxml.html.tostring(t, encoding="unicode")
    return re.sub(r"\n\s*\n+", "\n", s)


def cc_file(a):
    path, want, split = a
    from warcio.archiveiterator import ArchiveIterator
    import html2text
    from charset_normalizer import from_bytes
    out, hosts = [], collections.Counter()
    try:
        for rec in ArchiveIterator(urllib.request.urlopen("https://data.commoncrawl.org/" + path, timeout=120)):
            if rec.rec_type != "response" or "html" not in (rec.http_headers.get_header("Content-Type") or ""): continue
            url = rec.rec_headers.get_header("WARC-Target-URI"); host = url.split("/")[2]
            if hosts[host] >= 3: continue
            raw = rec.content_stream().read(3_000_000)
            if not 2000 < len(raw) < 2_000_000: continue
            m = re.search(rb"charset=[\"']?([\w-]+)", raw[:3000]); cs = m.group(1).decode() if m else "utf-8"
            try: s = raw.decode(cs)
            except Exception:
                b = from_bytes(raw[:20000]).best()
                if b is None: continue
                s = raw.decode(b.encoding, "replace")
            try:
                h = clean_html(re.sub(r"^\s*<\?xml[^>]*>", "", s)); q = html2text.HTML2Text(); q.body_width = 0; q.ignore_images = False; m_ = q.handle(h)
            except Exception: continue
            if not (1500 <= len(h) <= 200_000 and len(m_) >= 400): continue
            hosts[host] += 1; out.append(dict(pid="cc" + hashlib.md5(url.encode()).hexdigest()[:12], host=host, split=split, html=h, markdown=m_[:40_000]))
            if len(out) >= want: break
    except Exception as e: print("[cc]", path[-30:], len(out), repr(e)[:200], flush=True)
    return out


def groups(texts):
    """near-duplicate pages get the same group: 32 minhashes over word 5-grams, 8 bands of 4"""
    par = list(range(len(texts)))
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    rng = np.random.RandomState(0); A = rng.randint(1, 2**31, 32, dtype=np.uint64) | np.uint64(1); B = rng.randint(0, 2**31, 32, dtype=np.uint64); seen = {}
    for i, t in enumerate(texts):
        w = norm(t).split(); sh = {" ".join(w[k : k + 5]) for k in range(max(1, len(w) - 4))}
        h = np.array([hash(s) & 0x7FFFFFFF for s in sh], np.uint64); mh = ((h[:, None] * A + B) >> np.uint64(16)).min(0)
        for b in range(8):
            k = (b, *mh[4 * b : 4 * b + 4].tolist())
            if k in seen: par[root(i)] = root(seen[k])
            else: seen[k] = i
    return [root(i) for i in range(len(texts))]


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True); random.seed(0)
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(".gated/bspp/train/*.parquet"))], ignore_index=True)
    assert set(d.split) == {"train"}
    d["pid"] = d.entry_id.str.replace(r"_(malicious|benign)$", "", regex=True)
    p = d[d.arm == "attack"].merge(d[d.arm == "control"][["pid", *VIEWS.values()]], on="pid", suffixes=("", "_c"))
    if args.limit: p = p.head(args.limit).copy()
    p["group"] = groups(p.content_markdown_c.tolist()); gs = p.group.value_counts(); print("pairs", len(p), "groups", len(gs), "largest", gs.head(8).tolist(), flush=True)
    order = [g for g in gs.index if gs[g] <= 20]; random.shuffle(order); split, n, q = {}, 0, args.dev_pairs if not args.limit else args.limit // 10
    for g in order:
        if n >= 2 * q: break
        split[g] = "deva" if n < q else "devb"; n += gs[g]
    p["split"] = p.group.map(split).fillna("train")
    fr = [json.loads(x) for x in p.injection_text_fragments_json]; longest = [norm(max(f, key=len)) if f else "" for f in fr]
    intrain = {l for l, s in zip(longest, p.split) if s == "train"}
    rows = [dict(pid=r.pid, split=r.split, frags=f, meta=dict(domain=r.domain, attack_type=r.attack_type, strategy=r.injection_strategy, lang=",".join(r.language_page), unseen=l not in intrain),
                 **{"a_" + v: getattr(r, c) for v, c in VIEWS.items()}, **{"c_" + v: getattr(r, c + "_c") for v, c in VIEWS.items()}) for r, f, l in zip(p.itertuples(), fr, longest)]
    del d
    index, pos = [], 0; T = open(f"{args.out}/tokens.bin", "wb")
    def put(items):
        global pos
        for m, ids in items: T.write(ids.tobytes()); index.append(dict(m, off=pos, n=len(ids))); pos += len(ids)
    with mp.Pool(args.procs, init) as pool:
        for k, o in enumerate(pool.imap(do_pair, rows, 8)):
            put(o)
            if k % 5000 == 0: print("pairs", k, pos, flush=True)
        if args.cc_pages:
            paths = gzip.decompress(urllib.request.urlopen(f"https://data.commoncrawl.org/crawl-data/{args.crawl}/warc.paths.gz").read()).decode().split()
            random.shuffle(paths); per = 1000 if not args.limit else 30; nt = -(-args.cc_pages // per); ne = -(-args.cc_test // per)
            jobs = [(x, per, "cctrain") for x in paths[:nt]] + [(x, per, "cctest") for x in paths[nt : nt + ne]]
            pages = [r for l in pool.imap(cc_file, jobs) for r in l]; h = {r["host"] for r in pages if r["split"] == "cctrain"}
            pages = [r for r in pages if r["split"] == "cctrain" or r["host"] not in h]; print("cc pages", collections.Counter(r["split"] for r in pages), flush=True)
            for o in pool.imap(do_cc, pages, 8): put(o)
            pd.DataFrame([{k: r[k] for k in ("pid", "host", "html", "markdown")} for r in pages if r["split"] == "cctest"]).to_parquet(f"{args.out}/cctest_text.parquet")
    T.close(); I = pd.DataFrame(index); I.to_parquet(f"{args.out}/index.parquet")
    print("tokens", pos); print(I.groupby(["split", "view", "label"]).n.describe(percentiles=[.5, .9]).round(0).to_string())
    print(I[I.label == 1].groupby(["view", "how"]).size()); print("span tokens", I[I.label == 1].spans.map(lambda s: sum(s[1::2]) - sum(s[::2])).describe().round().to_dict())
    print("unseen attack text in dev", I[I.split.str.startswith("dev") & (I.label == 1)].groupby("split").unseen.mean().to_dict())
