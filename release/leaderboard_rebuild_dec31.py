"""2026-12-31: rebuild every row of the prompt-injection leaderboard from the full-window re-run (4d06df7e: baselines as shipped; 4dc353d8: ours and submissions).
python release/leaderboard_rebuild_dec31.py OUT.json   prints all changes against the live results.json"""
import glob, json, sys
from huggingface_hub import hf_hub_download
L = json.load(open(hf_hub_download("Horizon-Labs/prompt-injection-leaderboard", "results.json", repo_type="space")))
KEY = {"NotInject": "notinject", "XSTest": "xstest", "OR-Bench-hard": "orbench_hard", "Qualifire": "qualifire", "jackhhao": "jackhhao_test", "deepset": "deepset_test",
       "Simsonsun (recall)": "simsonsun_jailbreaks", "Boundary pairs": "boundary_pairs_test", "BIPIA": "bipia", "PIArena": "piarena", "LLMail-Inject p2 (recall)": "llmail_phase2",
       "Mindgard evasion (recall)": "mindgard_evasion", "Claim set (independent)": "claim_public"}
N = {}
for p in ("4d06df7e", "4dc353d8"):
    for f in glob.glob(f"/outputs/{p}*/eval_results.json") + glob.glob(f"/outputs/{p}*/claim/claim_results.json"):
        for m, v in json.load(open(f)).items(): N.setdefault(m.split("/")[-1], {}).update({k: x for k, x in v.items() if k != "_meta"})
for r in L["rows"]:
    n = N[r["model"].split("/")[-1]]; o = dict(r)
    for name, grp, m in L["sets"]:
        if KEY[name] not in n: print("   missing", r["model"], name); continue
        x = n[KEY[name]]; r[name] = x[m]
        if m == "f1" and name + " FPR" in r: r[name + " FPR"] = x["fpr"]
    ext = [s for s, g, _ in L["sets"] if g not in ("robustness", "independent")]; r["macro"] = sum(r[s] for s in ext) / len(ext)
    d = {k: (round(o[k], 3), round(r[k], 3)) for k in r if isinstance(r[k], float) and abs(r[k] - o[k]) >= .0015}
    print(r["model"], "macro %.4f -> %.4f" % (o["macro"], r["macro"]), {k: v for k, v in d.items() if k != "macro"})
print("\nranking:", [(r["model"].split("/")[1], round(r["macro"], 3)) for r in sorted(L["rows"], key=lambda r: -r["macro"])])
json.dump(L, open(sys.argv[1], "w"), indent=1)
