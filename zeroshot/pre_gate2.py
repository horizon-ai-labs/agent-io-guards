"""Condition for the gate of the second one-choice attempt: model A on evals_fresh2 against the two competitors.  python zeroshot/pre_gate2.py SIZE fresh2.json others.json   (others.json of the first attempt's gate, same sets)"""
import json, sys
import numpy as np
need = {"small": 0., "base": .02}[sys.argv[1]]; acc = lambda r: {k: v.get("all", v)["acc"] for k, v in r.items() if k[0] != "_"}
a = acc(next(iter(json.load(open(sys.argv[2])).values()))); O = {n.split("/")[-1]: acc(r) for n, r in json.load(open(sys.argv[3])).items()}; K = sorted(a); ok = True
assert len(K) == 12 and all(set(r) == set(K) for r in O.values())
print(f"{'':26s}{'A':>9s}" + "".join(f"{n[-26:]:>28s}" for n in O))
for k in K: print(f"{k:26s}{a[k]:9.4f}" + "".join(f"{r[k]:28.4f}" for r in O.values()))
for n, r in O.items(): d = float(np.mean([a[k] - r[k] for k in K])); ok &= d >= need; print(f"mean against {n}: {d:+.4f} (needs {need:+.3f})")
print("GATE MAY RUN" if ok else "GATE MUST NOT RUN")
