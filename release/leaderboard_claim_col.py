"""Prompt-injection leaderboard Space: (1) correct the disclosure (training data was deduplicated against these sets by EXACT match only;
near-duplicate overlap is reported in the model cards), (2) add an 'Independent claim set' column = F1 on the public half of
Horizon-Labs/prompt-injection-claim-set (job 1bf28302; kept out of the macro average). python release/leaderboard_claim_col.py"""
import json
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

S = "Horizon-Labs/prompt-injection-leaderboard"; api = HfApi(); sha = api.space_info(S).sha
res = json.load(open(hf_hub_download(S, "results.json", repo_type="space", revision=sha)))
html = open(hf_hub_download(S, "index.html", repo_type="space", revision=sha)).read()
C = json.load(open("release/evals/inj_claim_nov2026.json"))
key = lambda m: "meta-llama/" + m.split("/")[-1] if "Llama-Prompt-Guard" in m else m
claim = {key(m): v["public"]["f1"] for m, v in C.items()}; col = "Claim set (independent)"
assert col not in json.dumps(res["sets"])
res["sets"].append([col, "independent", "f1"])
for r in res["rows"]:
    r[col] = claim.get(r["model"])
assert all(r[col] is not None for r in res["rows"])
OLD = "We deduplicated our own training data against every set here, but the choice of sets reflects what we care about (agents,"
NEW = ("Our training data was deduplicated against these sets by exact match only; near-duplicate overlap (mostly well-known public jailbreak "
       "prompts) is reported in each model card, and the choice of sets reflects what we care about (agents,")
assert html.count(OLD) == 1; html = html.replace(OLD, NEW)
OLD2 = "Snapshot: 2026-09-23.</p>"
NEW2 = ("Snapshot: 2026-09-23.</p>\n<p class=\"muted\"><b>Claim set (independent)</b>, added 2026-11-30: F1 on the public half of the "
        "<a href=\"https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set\">prompt-injection claim set</a>, written by model "
        "families we never used for training data (12 languages, agent tool outputs and direct attacks). Not part of the macro average. "
        "Its threat model is ours, so it favours detectors built for agent tool outputs.</p>")
assert html.count(OLD2) == 1; html = html.replace(OLD2, NEW2)
html = html.replace("which also makes two of the listed models", "which also makes three of the listed models")
macro = html.count('"macro"')
print(api.create_commit(S, [CommitOperationAdd("results.json", json.dumps(res, indent=1).encode()), CommitOperationAdd("index.html", html.encode())],
                        repo_type="space", parent_commit=sha, commit_message="Correct dedup disclosure; add independent claim-set column").oid)
