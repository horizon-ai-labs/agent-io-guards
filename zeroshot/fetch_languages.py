"""Web texts in the added languages from HuggingFaceFW/fineweb-2 (ODC-By 1.0).  python zeroshot/fetch_languages.py OUT.parquet [WEB=4000] [SHORT=1500]      (no GPU)
Per language: WEB passages (up to 400 / 800 / 1,500 characters) and SHORT single lines (30 to 250 characters: titles, sentences), each from its own page; at most 3 pages of one web domain in a row of 1,000 to keep one site from filling a small corpus.
Columns as in gen_broad.py prep: src ("web" / "short"), sid, kind, template, labels, text, lang"""
import collections, hashlib, os, random, sys
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from languages_v2 import NEW
out = sys.argv[1]; WEB, SHORT = (int(x) for x in (sys.argv[2:4] + ["4000", "1500"][len(sys.argv) - 2:]))


def fetch(c):
    from datasets import load_dataset
    for _ in range(3):
        rng = random.Random(c); R, n, dom, seen = [], dict(web=0, short=0), collections.Counter(), set()
        try:
            for i, r in enumerate(load_dataset("HuggingFaceFW/fineweb-2", c, split="train", streaming=True)):
                if n["web"] >= WEB and n["short"] >= SHORT or i >= 150000: break
                if i % 1000 == 0: dom.clear()
                d, t = urlparse(r["url"]).netloc, r["text"].strip()
                if dom[d] >= 3 or r.get("language_score", 1) < .7: continue
                k = "short" if n["short"] < SHORT and rng.random() < .3 else "web"
                if n[k] >= (SHORT if k == "short" else WEB): k = "web" if k == "short" else "short"
                if k == "short": C = [x.strip() for x in t.split("\n") if 30 <= len(x.strip()) <= 250]; s = rng.choice(C[:6]) if C else ""
                else:
                    if len(t) < 200: continue
                    L = rng.choice([400, 800, 1500]); p = t.find("\n", rng.randint(0, len(t) - L)) if len(t) > L else -1; s = t[p + 1 : p + 1 + L].strip() if p >= 0 and len(t) - p > 200 else t[:L]
                h = hashlib.md5(" ".join(s.split()).lower()[:200].encode()).hexdigest()
                if not s or h in seen: continue
                seen.add(h); dom[d] += 1; n[k] += 1; R.append((k, "", "", "", [], s, NEW[c]))
            print(c, n, "pages read", i, flush=True); return R
        except Exception as e: print(c, "again:", repr(e)[:200], flush=True)
    return R


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as x: R = [r for p in x.map(fetch, NEW) for r in p]
    d = pd.DataFrame(R, columns=["src", "sid", "kind", "template", "labels", "text", "lang"]).sample(frac=1, random_state=7).reset_index(drop=True); d.to_parquet(out); print(len(d), "texts,", d.lang.nunique(), "languages", d.src.value_counts().to_dict(), flush=True); os._exit(0)
