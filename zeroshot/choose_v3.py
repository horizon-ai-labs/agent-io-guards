"""Choice rule of zero-shot v3 (COMPANY_STATE.md, pre-registered 2027-01-01), development sets only, seed 0.  python zeroshot/choose_v3.py REF REF_DIR RUN_DIR [RUN_DIR ...]
REF_DIR: a gate job's directory with the released model's scores (eval*.json; REF = its name there). RUN_DIR: r<i>_a<alpha> of zeroshot/run_interpolate.sh with MORE="zeroshot/evals_fresh eval_old_fresh"."""
import glob, json, sys
import numpy as np
V2 = ["minds14", "injongo", "masakhanews", "gnad10", "brighter", "dbpedia", "trec", "fast_decisions"]; DEV = ["massive", "banking77", "mtop", "clinc", "sib200", "emotion"]; OTHER = ["agnews", "yahoo", "sst2"]


def read(d, name=None):
    s = {}
    for p in glob.glob(f"{d}/eval*.json"):
        if "_preds_" in p: continue
        for m, r in json.load(open(p)).items():
            if name is None or m == name: s.update({k: v["all"].get("acc", v["all"].get("bacc")) for k, v in r.items() if isinstance(v, dict) and "all" in v})
    f = lambda p: float(np.mean([v for k, v in s.items() if k.startswith(p)])); return dict({k: v for k, v in s.items() if not k.startswith("fd_") and "_native_" not in k}, fast_decisions=f("fd_"), native_massive=f("massive_native_"), native_sib=f("sib200_native_"))


ref, ok = read(sys.argv[2], sys.argv[1]), []
for d in sys.argv[3:]:
    r = read(d); x = {k: r[k] - ref[k] for k in V2 + DEV + OTHER + ["xnli", "native_massive", "native_sib"]}; m = lambda K: float(np.mean([x[k] for k in K])); lo = lambda K: min(x[k] for k in K); gain = m(V2 + DEV)
    good = lo(V2) >= -.02 and m(DEV) >= .02 and lo(DEV) >= -.02 and m(OTHER) >= -.01 and x["xnli"] >= -.01 and min(x["native_massive"], x["native_sib"]) >= -.01
    print(f"{d.rstrip('/').split('/')[-1]:10s} {'ok ' if good else 'out'} gain over all {gain:+.4f} | v2 fresh mean {m(V2):+.4f} worst {min(V2, key=x.get)} {lo(V2):+.4f} | dev mean {m(DEV):+.4f} worst {min(DEV, key=x.get)} {lo(DEV):+.4f} | others {m(OTHER):+.4f} xnli {x['xnli']:+.4f} native {x['native_massive']:+.4f} {x['native_sib']:+.4f} | brighter {x['brighter']:+.4f}")
    if good: ok.append((gain, d))
print("CHOICE:", max(ok)[1] if ok else "none qualifies: the size closes")
