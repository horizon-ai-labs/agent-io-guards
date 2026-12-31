"""BrowseSafe++ control pages that share text with BrowseSafe-Bench (train or test): the two collections come from the same makers and partly from the same pages. python web/clean_pages.py THR -> .gated/bspp/overlap_bsb.parquet {entry_id, share}; counts only"""
import glob, re, sys, unicodedata
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
s = open("rerank/decontam_long.py").read(); N = 40; exec(s[s.index("norm = "):s.index("mt = ")])
strip = lambda t: re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", t, flags=re.S); thr = float(sys.argv[1]); has = lambda w, E: (E[np.minimum(np.searchsorted(E, w), len(E) - 1)] == w).mean() if len(w) else 0
B = {sp: [windows(strip(t)) for t in pd.read_parquet(hf_hub_download("perplexity-ai/browsesafe-bench", f"{sp}.parquet", repo_type="dataset"), columns=["content"]).content] for sp in ("train", "test")}
A = [(i, windows(strip(t))) for p in sorted(glob.glob(".gated/bspp/train/*.parquet")) for r in [pd.read_parquet(p, columns=["entry_id", "arm", "content_html"])] for i, t in zip(r.entry_id[r.arm == "control"], r.content_html[r.arm == "control"])]
E = np.unique(np.concatenate(B["train"] + B["test"])); z = np.array([has(w, E) for _, w in A]); pd.DataFrame(dict(entry_id=[i for i, _ in A], share=z)).to_parquet(".gated/bspp/overlap_bsb.parquet")
print("control pages", len(A), "share quantiles", np.quantile(z, [.1, .25, .5, .75, .9]).round(3), {t: int((z >= t).sum()) for t in (.02, .05, .1, .2, .5)})
for t in (.05, thr, .2):
    K = np.unique(np.concatenate([w for (_, w), s in zip(A, z) if s < t]))
    for sp in B: y = np.array([has(w, K) for w in B[sp]]); print("keep pages below", t, "->", sp, "pages with >= 10 / 20 / 50% of their windows in the kept pages:", (y >= .1).mean().round(4), (y >= .2).mean().round(4), (y >= .5).mean().round(4), flush=True)
