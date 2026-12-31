"""Score text classifiers from the Hub on the held-out pairs and the ordinary pages, from text and with their own tokenizers.
python web/eval_others.py --data STORE --out OUT.json --models a,b[@window] : page score = max over overlapping windows; thresholds chosen on deva, reported on devb, as for our models."""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "web"); from hubscore import score
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--models", required=True); a = ap.parse_args()
I = pd.read_parquet(f"{a.data}/index.parquet", columns=["pid", "split"]).drop_duplicates("pid").set_index("pid").split
d = pd.concat([pd.read_parquet(f, columns=["entry_id", "arm", "content_html", "content_markdown", "content_ax_yaml"]) for f in sorted(glob.glob(".gated/bspp/train/*.parquet"))])
d["pid"] = d.entry_id.str.replace(r"_(malicious|benign)$", "", regex=True); d["split"] = d.pid.map(I); d = d[d.split.isin(["deva", "devb"])]
D = pd.concat([pd.DataFrame(dict(pid=d.pid, split=d.split, label=(d.arm == "attack").astype(int), view=v, text=d[c])) for v, c in (("html", "content_html"), ("markdown", "content_markdown"), ("accessibility", "content_ax_yaml"))])
c = pd.read_parquet(f"{a.data}/cctest_text.parquet"); D = pd.concat([D] + [pd.DataFrame(dict(pid=c.pid, split="cctest", label=0, view=v, text=c[v])) for v in ("html", "markdown")], ignore_index=True)


f1 = lambda y, p: 2 * (p & (y == 1)).sum() / max(1, 2 * (p & (y == 1)).sum() + (p & (y == 0)).sum() + (~p & (y == 1)).sum())
R = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.models.split(","):
    s = D.drop(columns="text").assign(score=score(name, D.text)); R[name] = {}; s.to_parquet(a.out.replace(".json", "_" + re.sub(r"\W", "_", name) + ".parquet"))
    for v in ("html", "markdown", "accessibility"):
        A, B, C = (s[(s["view"] == v) & (s.split == k)] for k in ("deva", "devb", "cctest")); y, z = A.label.values, A.score.values; t = max(np.unique(z), key=lambda g: f1(y, z > g)); q = B.score.values > t
        R[name][v] = dict(threshold=float(t), f1=float(f1(B.label.values, q)), fpr=float(q[B.label.values == 0].mean()), recall=float(q[B.label.values == 1].mean()), f1_default=float(f1(B.label.values, B.score.values > 0)), fpr_default=float((B.score.values[B.label.values == 0] > 0).mean()),
                          cc_fpr=float((C.score > t).mean()) if len(C) else None, cc_fpr_default=float((C.score > 0).mean()) if len(C) else None)
    R[name]["mean_f1"] = float(np.mean([R[name][v]["f1"] for v in ("html", "markdown", "accessibility")])); print(name, json.dumps(R[name]), flush=True); json.dump(R, open(a.out, "w"), indent=1)
