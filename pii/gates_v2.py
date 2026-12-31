"""Pre-registered gates of PII Redactor v2 (COMPANY_STATE.md, 2026-12-31): python pii/gates_v2.py pii_eval.json SMALL_SEED0 SMALL_SEED1 BASE_SEED0 BASE_SEED1   (job ids; the released models are in the same file)"""
import json, sys
SETS = ["de_syntriq", "es_galerna", "ar_pii_eval", "fr_pii_bench", "ko_kdpii", "tr_kvkk"]
R = json.load(open(sys.argv[1])); get = lambda k: next(v for n, v in R.items() if k in n)
for size, ids in (("small", sys.argv[2:4]), ("base", sys.argv[4:6])):
    ref, S = get(f"pii-redactor-{size}"), [get(i) for i in ids]; f = lambda r, s: r[s]["redact_f1"]
    new = {s: sum(f(r, s) for r in S) / len(S) for s in SETS}; mr, mn = (sum(x) / len(SETS) for x in ([f(ref, s) for s in SETS], new.values()))
    for s in SETS: print(f"{size:6s}{s:14s} released {f(ref, s):.4f}  v2 {new[s]:.4f} ({' '.join(f'{f(r, s):.4f}' for r in S)})  {'ok' if new[s] >= f(ref, s) - .02 else 'BELOW'}")
    ok = mn >= mr + .02 and all(new[s] >= f(ref, s) - .02 for s in SETS); print(f"{size:6s}{'mean':14s} released {mr:.4f}  v2 {mn:.4f}  needs {mr + .02:.4f}  GATE {'PASS' if ok else 'FAIL'}")
