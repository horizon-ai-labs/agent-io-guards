"""The pre-registered gate of the single-pass line, second attempt (COMPANY_STATE.md, 2027-01-02 10:58), once per size.  python zeroshot/gate_single2.py SIZE DIR      SIZE = small | base
DIR holds the files of run_gate_single2.sh: runs.json (average A, average B), others.json (the two competitors), nli.json (our released NLI model), speed_single.json, speed_nli.json. 14 sets of evals_fresh3: files with a common prefix are averaged into one set. Means over A and B, no rounding."""
import json, sys
import numpy as np
size, d = sys.argv[1:]; need = {"small": 0., "base": .02}[size]; GROUPS = ("news_asia", "news_africa2", "news_west", "ratings", "hint3")
R = {n: json.load(open(f"{d}/{n}.json")) for n in ("runs", "others", "nli", "speed_single", "speed_nli")}
files = lambda r: {k: v.get("all", v)["acc"] for k, v in r.items() if k[0] != "_"}   # a set that failed has no accuracy: stop
def sets(f):
    o = {}
    for k, v in f.items(): o.setdefault(next((g for g in GROUPS if k.startswith(g + "_")), k), []).append(v)
    return {k: float(np.mean(v)) for k, v in o.items()}
assert len(R["runs"]) == 2 and len(R["others"]) == 2 and len(R["nli"]) == 1, {n: list(r) for n, r in R.items()}
F = [files(r) for n in ("runs", "others", "nli") for r in R[n].values()]; assert all(set(f) == set(F[0]) for f in F) and len(F[0]) == 22, [len(f) for f in F]
S = [sets(f) for f in F]; K = sorted(S[0]); assert len(K) == 14, K
ours = {k: (S[0][k] + S[1][k]) / 2 for k in K}; names = [n.split("/")[-1] for n in [*R["others"], *R["nli"]]]; REF = dict(zip(names, S[2:])); nli = names[-1]
def table(keys, rows):
    for k in keys: print(f"{k:26s}" + "".join(f"{r[k]:9.4f}" for r in rows[:2]) + "".join(f"{r[k]:28.4f}" for r in rows[2:]))
print(f"{'':26s}{'A':>9s}{'B':>9s}" + "".join(f"{n[-26:]:>28s}" for n in names)); table(K, S)
print(f"{'mean':26s}" + "".join(f"{np.mean(list(r.values())):9.4f}" for r in S[:2]) + "".join(f"{np.mean(list(r.values())):28.4f}" for r in S[2:]))
print("\nsingle files of the grouped sets"); table(sorted(k for k in F[0] if k not in K), F); print()
G = {}
for n, r in REF.items():
    x = [ours[k] - r[k] for k in K]; t = -.01 if n == nli else need; G[f"mean against {n} >= {t:+.3f}"] = (float(np.mean(x)), t); G[f"worst set against {n} >= -.080 ({K[int(np.argmin(x))]})"] = (float(min(x)), -.08)
s1, s2 = next(iter(R["speed_single"].values()))["massive"]["seconds"], next(iter(R["speed_nli"].values()))["_meta"]["sets"]["massive"]; G["times the speed of our NLI model on MASSIVE >= 3"] = (s2 / s1, 3)
for k, (v, t) in G.items(): print(f"{'PASS' if v >= t else 'FAIL'}  {k}: {v:+.4f}")
print("GATE", size, "PASSED" if all(v >= t for v, t in G.values()) else "FAILED")
