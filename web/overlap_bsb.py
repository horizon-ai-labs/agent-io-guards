"""Do pages of BrowseSafe-Bench share text with the BrowseSafe++ train control pages we train on? Hashed 40-character windows (rerank/decontam_long.py). Counts only; the labels and pages of the test split are not shown.
python web/overlap_bsb.py [N_SHARDS]"""
import glob, re, sys, unicodedata
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
s = open("rerank/decontam_long.py").read(); N = 40; exec(s[s.index("norm = "):s.index("mt = ")])
strip = lambda t: re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", t, flags=re.S)
S = {}
for k, f in (("html", lambda t: t), ("text only", strip)):
    E = np.unique(np.concatenate([windows(f(t)) for p in sorted(glob.glob(".gated/bspp/train/*.parquet"))[: int(sys.argv[1]) if len(sys.argv) > 1 else 99] for r in [pd.read_parquet(p, columns=["arm", "content_html"])] for t in r.content_html[r.arm == "control"]]))
    for sp in ("train", "test"):
        c = pd.read_parquet(hf_hub_download("perplexity-ai/browsesafe-bench", f"{sp}.parquet", repo_type="dataset"), columns=["content"]).content; c = c.sample(min(len(c), 3000), random_state=0)
        z = np.array([(E[np.minimum(np.searchsorted(E, w), len(E) - 1)] == w).mean() if len(w) else 0 for w in (windows(f(t)) for t in c)]); print(k, sp, len(c), "share of a page's windows found in the control pages: quantiles .5 .9 .99", np.quantile(z, [.5, .9, .99]).round(3), "pages with >= 20%:", (z >= .2).mean().round(4), ">= 50%:", (z >= .5).mean().round(4), flush=True)
