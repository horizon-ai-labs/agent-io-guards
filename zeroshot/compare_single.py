"""Table of evaluate_zs.py / evaluate_single.py results.  python zeroshot/compare_single.py NAME=res.json[:model] ...   (several files for one name: comma-separated)
Mean over sets, with fast-decisions, native MASSIVE and native SIB-200 as one set each (the choice criterion of the single-pass line)."""
import json, sys
import numpy as np
T = {}
for a in sys.argv[1:]:
    n, fs = a.split("=", 1); s = {}
    for f in fs.split(","):
        p, _, m = f.partition(":"); d = json.load(open(p)); r = d[m] if m else next(iter(d.values()))
        for k, v in r.items():
            if isinstance(v, dict) and k != "xnli": v = v.get("all", v); s[k] = v["acc"] if "acc" in v else None
    for new, pre in (("fast_decisions", "fd_"), ("native_massive", "massive_native_"), ("native_sib200", "sib200_native_")):
        x = [v for k, v in s.items() if k.startswith(pre)]; s = {k: v for k, v in s.items() if not k.startswith(pre)}
        if x: s[new] = float(np.mean(x))
    T[n] = s
K = [k for k in next(iter(T.values())) if all(s.get(k) is not None for s in T.values())]
print(f"{'':22s}" + "".join(f"{n[:11]:>12s}" for n in T))
for k in K: print(f"{k:22s}" + "".join(f"{s[k]:12.3f}" for s in T.values()))
print(f"{'MEAN of ' + str(len(K)):22s}" + "".join(f"{np.mean([s[k] for k in K]):12.4f}" for s in T.values()))
