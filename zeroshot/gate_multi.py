"""The pre-registered gate of the several-labels line (COMPANY_STATE.md, 2027-01-02), once per size.  python zeroshot/gate_multi.py SIZE DIR
DIR holds the files of run_gate_multi.sh: runs.json (A, B), others.json (two competitors), nli.json (our released NLI model), one_A.json, one_B.json (the 17 one-choice development sets). Means over A and B, no rounding."""
import json, sys
import numpy as np
size, D = sys.argv[1:3]; f1, ap, one = dict(small=(0., 0., .6107), base=(.02, .01, .6618))[size]; J = lambda n: json.load(open(f"{D}/{n}.json")); runs, others, nli = J("runs"), J("others"), J("nli")
K = sorted("eurlex cedr toxic_pt kmhas maltese_news goodreads litcovid".split()); assert len(runs) == 2 and len(others) == 2 and len(nli) == 1 and all(sorted(r) == K for r in (*runs.values(), *others.values(), *nli.values())), {n: sorted(r) for x in (runs, others, nli) for n, r in x.items()}
ours = {k: {m: float(np.mean([r[k][m] for r in runs.values()])) for m in ("ap_label", "f1_50", "per_text")} for k in K}; REF = {n.split("/")[-1]: r for n, r in {**others, **nli}.items()}; last = next(iter(nli)).split("/")[-1]; G = {}
for m in ("ap_label", "f1_50", "per_text"):
    print(f"\n{m:16s}{'A':>9s}{'B':>9s}" + "".join(f"{n[-26:]:>28s}" for n in REF))
    for k in K: print(f"{k:16s}" + "".join(f"{r[k][m]:9.4f}" for r in runs.values()) + "".join(f"{r[k][m]:28.4f}" for r in REF.values()))
for n, r in REF.items():
    d = {m: [ours[k][m] - r[k][m] for k in K] for m in ("ap_label", "f1_50")}; t = (0., -.01) if n == last else (f1, ap)
    G[f"F1 at .5, mean against {n} >= {t[0]:+.3f}"] = (float(np.mean(d["f1_50"])), t[0]); G[f"ap_label, mean against {n} >= {t[1]:+.3f}"] = (float(np.mean(d["ap_label"])), t[1])
    if n != last: G[f"ap_label, worst set against {n} >= -.100 ({K[int(np.argmin(d['ap_label']))]})"] = (float(min(d["ap_label"])), -.1)


def seventeen(p):
    s = {k: v.get("all", v)["acc"] for k, v in next(iter(json.load(open(p)).values())).items() if k != "xnli" and isinstance(v, dict) and "acc" in v.get("all", v)}
    fd = [v for k, v in s.items() if k.startswith("fd_")]; s = {k: v for k, v in s.items() if not k.startswith(("fd_", "massive_native_", "sib200_native_"))}; s["fast_decisions"] = float(np.mean(fd))   # as compare_single.py with the competitors' file, which has no native label sets
    assert len(s) == 17, sorted(s); return float(np.mean(list(s.values())))


G[f"one choice, mean of 17 development sets >= {one}"] = (float(np.mean([seventeen(f"{D}/one_{x}.json") for x in "AB"])), one); print()
for k, (v, t) in G.items(): print(f"{'PASS' if v >= t else 'FAIL'}  {k}: {v:+.4f}")
print("GATE several labels", size, "PASSED" if all(v >= t for v, t in G.values()) else "FAILED")
