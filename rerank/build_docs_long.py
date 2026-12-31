"""Long web documents for the reranker (FineWeb-2 / FineWeb, ODC-BY): whole pages in four length bands, and one passage of each page for which a query is written (rerank/gen_queries.py).
python rerank/build_docs_long.py OUT_DIR [PER_LANG]   (CPU job)  -> docs.parquet {pid, text, lang, url, a, b}, windows.parquet {pid, text = the page's characters a:b, lang}
Bands in characters: 1,500 to 4,000, to 10,000, to 20,000, to 40,000 (half of that for Chinese, Japanese, Korean and Thai); longer pages are cut at 40,000. A quarter of PER_LANG per band, English 5 x PER_LANG."""
import os, random, re, sys, time
from multiprocessing import Pool
sys.argv, ARGS = sys.argv[:1] + ["x"], sys.argv[1:]
from build_passages import FW, LANGS
OUT, PER = ARGS[0], int(ARGS[1]) if len(ARGS) > 1 else 3000
BANDS = (1500, 4000, 10000, 20000, 40000); DENSE = {"cmn_Hani", "jpn_Jpan", "kor_Hang", "tha_Thai"}


def window(t, rng):
    """a passage of 300 to 1,500 characters at whole paragraphs or sentences, anywhere in the page"""
    cut = [0] + [m.end() for m in re.finditer(r"\n+|(?<=[.!?。！？।؟።])\s+|(?<=[。！？])", t)] + [len(t)]; k = rng.randrange(len(cut) - 1); a = cut[k]; n = rng.randint(300, 1500)
    b = next((c for c in cut[k + 1:] if c - a >= n), len(t))
    return (a, b) if 200 <= b - a <= 3000 else None


def collect(args):
    lang, repo, files, per = args
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    rng, fs, rows, f_ = random.Random(23 + sum(map(ord, lang))), HfFileSystem(), [], 2 if lang in DENSE else 1; need = [per // 4] * 4; t0 = time.time()

    def retry(fn):
        for k in range(6):
            try: return fn()
            except Exception:
                if k == 5: raise
                time.sleep(20 * (k + 1))
    try:
        for f in files:
            pf = retry(lambda: pq.ParquetFile(fs.open(f"datasets/{repo}/{f}"))); G = list(range(pf.num_row_groups)); rng.shuffle(G)
            for g in G:
                if not any(need) or time.time() - t0 > 5400: break
                tb = retry(lambda: pf.read_row_group(g, columns=["text", "url"]))
                for t, u in zip(tb.column("text").to_pylist(), tb.column("url").to_pylist()):
                    t = (t or "").strip()[: BANDS[-1] // f_]; k = sum(len(t) * f_ > x for x in BANDS[1:-1])
                    if len(t) * f_ < BANDS[0] or not need[k]: continue
                    w = next((w for w in (window(t, rng) for _ in range(5)) if w), None)
                    if w: rows.append((t, lang, u, *w)); need[k] -= 1
    except Exception as e:
        print(lang, "failed", e, flush=True)
    print(lang, len(rows), "missing per band", need, f"{time.time() - t0:.0f}s", flush=True); return rows


if __name__ == "__main__":
    import pandas as pd
    jobs = [("eng_Latn", "HuggingFaceFW/fineweb", FW["fineweb_eng"], PER * 5)] + [(l, "HuggingFaceFW/fineweb-2", FW["fineweb2"][l], PER) for l in LANGS]
    with Pool(int(os.environ.get("NPROC", 14))) as p: res = p.map(collect, jobs, chunksize=1)
    d = pd.DataFrame([r for rs in res for r in rs], columns=["text", "lang", "url", "a", "b"]).drop_duplicates("text").reset_index(drop=True); d.insert(0, "pid", range(20_000_000, 20_000_000 + len(d)))
    os.makedirs(OUT, exist_ok=True); d.to_parquet(f"{OUT}/docs.parquet"); d.assign(text=[t[a:b] for t, a, b in zip(d.text, d.a, d.b)])[["pid", "text", "lang"]].to_parquet(f"{OUT}/windows.parquet")
    print("documents", len(d), d.lang.nunique(), "languages", d.text.str.len().describe().round().to_dict(), flush=True); os._exit(0)
