"""Table of held-out results per run: python web/summary.py dev_scores.parquet [...]  (thresholds per view from deva; F1 on devb: all pairs, and pairs whose attack text is new)"""
import sys
import numpy as np, pandas as pd
N = pd.read_parquet(".gated/bspp/novelty.parquet").set_index("pid").seen
f1 = lambda y, p: 2 * (p & y).sum() / max(1, 2 * (p & y).sum() + (p & ~y).sum() + (~p & y).sum())
for path in sys.argv[1:]:
    D = pd.read_parquet(path); D["seen"] = D.pid.map(N); out, A_, B_, C_ = [], [], [], []
    for v in ("html", "markdown", "accessibility"):
        A, B, C = (D[(D["view"] == v) & (D.split == s)] for s in ("deva", "devb", "cctest")); y = (A.label == 1).values; t = max(np.unique(A.score), key=lambda g: f1(y, A.score.values > g))
        yb, p = (B.label == 1).values, B.score.values > t; n = (B.seen <= .2).values; da = (A.seen <= .2).values
        A_.append(f1(y[da], A.score.values[da] > t)); B_.append(f1(yb, p)); C_.append(f1(yb[n], p[n]))
        out.append(f"{v[:4]} t={t:.2f} F1 {f1(yb, p):.3f} new {f1(yb[n], p[n]):.3f} FPR {p[~yb].mean():.3f} rec {p[yb].mean():.3f}" + (f" cc {(C.score > t).mean():.3f}" if len(C) else ""))
    print(path.split("/")[2][:8] if path.startswith("/outputs") else path, f"| deva-new {np.mean(A_):.4f} devb {np.mean(B_):.4f} devb-new {np.mean(C_):.4f} |", " | ".join(out))
