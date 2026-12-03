"""Prompt-injection leaderboard Space: base row -> v2.3 (as-shipped eval fc17bf0b; claim column = public half). python release/leaderboard_base23.py"""
import glob, json
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
S = "Horizon-Labs/prompt-injection-leaderboard"; api = HfApi(); sha = api.space_info(S).sha
res = json.load(open(hf_hub_download(S, "results.json", repo_type="space", revision=sha)))
E = list(json.load(open(glob.glob("/outputs/fc17bf0b-*/eval_results.json")[0])).values())[0]
CL = json.load(open("release/evals/inj_claim_base_v23.json"))
K = {"NotInject": ("notinject", "acc"), "XSTest": ("xstest", "acc"), "OR-Bench-hard": ("orbench_hard", "acc"), "Qualifire": ("qualifire", "f1"),
     "jackhhao": ("jackhhao_test", "f1"), "deepset": ("deepset_test", "f1"), "Simsonsun (recall)": ("simsonsun_jailbreaks", "acc"),
     "Boundary pairs": ("boundary_pairs_test", "f1"), "BIPIA": ("bipia", "f1"), "PIArena": ("piarena", "f1"), "LLMail-Inject p2 (recall)": ("llmail_phase2", "acc"),
     "Mindgard evasion (recall)": ("mindgard_evasion", "acc")}
r = next(x for x in res["rows"] if x["model"] == "Horizon-Labs/prompt-injection-guard-base"); old_macro = r["macro"]
for name, (k, m) in K.items():
    r[name] = E[k][m]
    if m == "f1":
        r[name + " FPR"] = E[k]["fpr"]
r["Claim set (independent)"] = CL["public"]["f1"]
EXT = ["NotInject", "XSTest", "OR-Bench-hard", "Qualifire", "jackhhao", "deepset", "Simsonsun (recall)", "Boundary pairs", "BIPIA", "PIArena", "LLMail-Inject p2 (recall)"]
r["macro"] = sum(r[n] for n in EXT) / len(EXT); print("base macro", round(old_macro, 4), "->", round(r["macro"], 4))
print(api.create_commit(S, [CommitOperationAdd("results.json", json.dumps(res, indent=1).encode())], repo_type="space", parent_commit=sha,
                        commit_message="Base row -> v2.3").oid)
