"""External check on BrowseSafe-Bench (Perplexity, MIT; HTML pages, no overlap in construction with our training pairs).
python web/eval_bsb.py --out OUT.json --models a,b[@window] --splits train,test [--n 3000]
Its train split serves as a development set (a fixed random sample), its test split is for the final report. Threshold: the html threshold in MODEL/dev.json when there is one, and 0 (the model's own argmax)."""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "web"); from hubscore import score
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--models", required=True); ap.add_argument("--splits", default="train"); ap.add_argument("--n", type=int, default=3000); a = ap.parse_args()


def stats(y, q): tp = (q & y).sum(); return dict(f1=float(2 * tp / max(1, 2 * tp + (q & ~y).sum() + (~q & y).sum())), recall=float(q[y].mean()), fpr=float(q[~y].mean()))


R = {}
for sp in a.splits.split(","):
    d = pd.read_parquet(hf_hub_download("perplexity-ai/browsesafe-bench", f"{sp}.parquet", repo_type="dataset"))
    if sp == "train" and a.n < len(d): d = d.sample(a.n, random_state=0)
    d = d.reset_index(drop=True); y = (d.label == "yes").values; print(sp, len(d), "attacked", int(y.sum()), flush=True)
    for name in a.models.split(","):
        z = score(name, d.content); p = f"{name.partition('@')[0]}/dev.json"; r = dict(auc=float(roc_auc_score(y, z)), at_0=stats(y, z > 0)); t = json.load(open(p))["dev"]["html"]["threshold"] if os.path.exists(p) else None
        if t is not None: r["at_threshold"] = dict(threshold=t, **stats(y, z > t))
        R[f"{sp}|{name}"] = r; print(sp, name, json.dumps(r), flush=True); json.dump(R, open(a.out, "w"), indent=1)
        pd.DataFrame(dict(label=y, score=z)).to_parquet(a.out.replace(".json", f"_{sp}_" + re.sub(r"\W", "_", name)[-60:] + ".parquet"))
