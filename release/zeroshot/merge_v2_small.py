"""Evaluation files of zero-shot small v2.0 for the cards and the leaderboard.  python release/zeroshot/merge_v2_small.py RELEASE_JOB_DIR FRESH_JOB_DIR
release/evals/zs_small.json becomes v2.0 (v1.3 is kept as zs_small_v1.3.json), zs_native_labels.json gets its native-label means, zs_fresh.json holds the eight fresh sets for all compared models."""
import json, os, sys
import numpy as np
job, fresh = sys.argv[1:3]; E = "release/evals"; J = lambda p: json.load(open(p)); D = lambda x, p: json.dump(x, open(p, "w"), indent=1); one = lambda p: next(iter(J(p).values()))
if not os.path.exists(f"{E}/zs_small_v1.3.json"): D(J(f"{E}/zs_small.json"), f"{E}/zs_small_v1.3.json")
me = {k: v for f in ("eval", "eval2") for k, v in one(f"{job}/{f}.json").items() if k != "_meta"}; n = one(f"{job}/eval_native.json")
me["native_labels"] = {k: float(np.mean([v["all"]["acc"] for s, v in n.items() if s.startswith(k + "_native_")])) for k in ("massive", "sib200")}; D(me, f"{E}/zs_small.json")
nat = J(f"{E}/zs_native_labels.json"); nat["small"] = me["native_labels"]; D(nat, f"{E}/zs_native_labels.json")
F = J(f"{fresh}/fresh.json"); S = "Horizon-Labs/multilingual-zeroshot-small"; F[S + " v1.3"] = F.pop(S); F[S] = one(f"{job}/eval_fresh.json"); F = {m: {k: v for k, v in r.items() if k != "_meta"} for m, r in F.items()}
for r in F.values(): r["fast_decisions"] = {"all": {"acc": float(np.mean([v["all"]["acc"] for k, v in r.items() if k.startswith("fd_")])), "n": sum(v["all"]["n"] for k, v in r.items() if k.startswith("fd_"))}}
D(F, f"{E}/zs_fresh.json"); print(me["native_labels"]); K = ["minds14", "injongo", "masakhanews", "gnad10", "brighter", "dbpedia", "trec", "fast_decisions"]
for m, r in F.items(): print(f"{m:60s}", *(f"{r[k]['all']['acc']:.3f}" for k in K), f"{np.mean([r[k]['all']['acc'] for k in K]):.3f}")
