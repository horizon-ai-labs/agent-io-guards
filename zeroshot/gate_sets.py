"""The pre-registered zero-shot v2 gate (COMPANY_STATE.md, 2027-01-01).  python zeroshot/gate_sets.py REF RUN0 RUN1 DIR [DIR ...]
Each DIR holds eval*.json files of evaluate_zs.py (evals, evals2, evals_fresh, native); REF / RUNi = model names (or unique parts of them) in those files. 2-seed means, no rounding."""
import glob, json, sys
import numpy as np
S = {}
for d in sys.argv[4:]:
    for p in glob.glob(f"{d}/eval*.json"):
        if "_preds_" in p: continue
        for m, r in json.load(open(p)).items(): S.setdefault(m, {}).update({k: v["all"].get("acc", v["all"].get("bacc")) for k, v in r.items() if isinstance(v, dict) and "all" in v})


def get(n):
    M = [m for m in S if n in m]; assert len(M) == 1, (n, M); s = S[M[0]]; f = lambda p: float(np.mean([v for k, v in s.items() if k.startswith(p)])); return dict({k: v for k, v in s.items() if not k.startswith("fd_") and "_native_" not in k}, fast_decisions=f("fd_"), native_massive=f("massive_native_"), native_sib=f("sib200_native_"))


ref, runs = get(sys.argv[1]), [get(x) for x in sys.argv[2:4]]; d = {k: np.mean([r[k] for r in runs]) - ref[k] for k in ref}
FRESH = ["minds14", "injongo", "masakhanews", "gnad10", "brighter", "dbpedia", "trec", "fast_decisions"]; DEV = ["massive", "banking77", "mtop", "clinc", "sib200", "emotion"]; OTHER = ["agnews", "yahoo", "sst2"]
for k in FRESH + DEV + OTHER + ["xnli", "native_massive", "native_sib"]: print(f"{k:16s} released {ref[k]:.4f}  runs " + " ".join(f"{r[k]:.4f}" for r in runs) + f"  diff {d[k]:+.4f}")
m = lambda K: float(np.mean([d[k] for k in K])); lo = lambda K: float(min(d[k] for k in K))
G = {"1 fresh mean >= +.030": (m(FRESH), .03), "1 fresh worst >= -.020": (lo(FRESH), -.02), "2 dev mean >= +.020": (m(DEV), .02), "2 dev worst >= -.020": (lo(DEV), -.02), "2 AG/Yahoo/SST-2 mean >= -.010": (m(OTHER), -.01), "3 XNLI >= -.010": (d["xnli"], -.01), "3 native worst >= -.010": (lo(["native_massive", "native_sib"]), -.01)}
for k, (v, t) in G.items(): print(f"{'PASS' if v >= t else 'FAIL'}  {k}: {v:+.4f}")
print("GATE", "PASSED" if all(v >= t for v, t in G.values()) else "FAILED")
