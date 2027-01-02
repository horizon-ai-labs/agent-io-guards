"""The pre-registered gate of the single-pass line (COMPANY_STATE.md, 2027-01-02), once per size.  python zeroshot/gate_single.py SIZE DIR [DIR ...]      SIZE = small | base
Each DIR holds the files of run_gate_single.sh: runs.json (seed 0, seed 1), others.json (the two competitors), nli.json (our released NLI model), speed_single.json, speed_nli.json. Two-seed means, no rounding."""
import glob, json, sys
import numpy as np
size = sys.argv[1]; need = {"small": 0., "base": .02}[size]
R = {n: {} for n in ("runs", "others", "nli", "speed_single", "speed_nli")}
for d in sys.argv[2:]:
    for n in R:
        for p in glob.glob(f"{d}/{n}.json"): R[n].update(json.load(open(p)))
acc = lambda r: {k: v.get("all", v)["acc"] for k, v in r.items() if k[0] != "_"}   # a set that failed has no accuracy: stop
runs = [acc(r) for r in R["runs"].values()]; assert len(runs) == 2 and len(R["others"]) == 2 and len(R["nli"]) == 1, {n: list(r) for n, r in R.items()}
K = sorted(runs[0]); assert len(K) == 12; ours = {k: float(np.mean([r[k] for r in runs])) for k in K}
REF = {n.split("/")[-1]: acc(r) for n, r in {**R["others"], **R["nli"]}.items()}; nli = next(iter(R["nli"])).split("/")[-1]
print(f"{'':26s}{'seed 0':>9s}{'seed 1':>9s}" + "".join(f"{n[-26:]:>28s}" for n in REF))
for k in K: print(f"{k:26s}" + "".join(f"{r[k]:9.4f}" for r in runs) + "".join(f"{r[k]:28.4f}" for r in REF.values()))
G = {}
for n, r in REF.items():
    d = [ours[k] - r[k] for k in K]; t = -.01 if n == nli else need; G[f"mean against {n} >= {t:+.3f}"] = (float(np.mean(d)), t); G[f"worst set against {n} >= -.080 ({K[int(np.argmin(d))]})"] = (float(min(d)), -.08)
s1, s2 = next(iter(R["speed_single"].values()))["massive"]["seconds"], next(iter(R["speed_nli"].values()))["_meta"]["sets"]["massive"]; G["times the speed of our NLI model on MASSIVE >= 3"] = (s2 / s1, 3)
for k, (v, t) in G.items(): print(f"{'PASS' if v >= t else 'FAIL'}  {k}: {v:+.4f}")
print("GATE", size, "PASSED" if all(v >= t for v, t in G.values()) else "FAILED")
