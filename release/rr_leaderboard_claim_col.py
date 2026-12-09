"""Retrieval leaderboard Space: add 'Claim set (independent)' = nDCG@10 on the public half of Horizon-Labs/multilingual-rerank-claim-set
(job 6e39a85f; models scored there only; not part of 'mean'). python release/rr_leaderboard_claim_col.py"""
import json
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
S = "Horizon-Labs/multilingual-retrieval-leaderboard"; api = HfApi(); sha = api.space_info(S).sha
res = json.load(open(hf_hub_download(S, "results.json", repo_type="space", revision=sha)))
html = open(hf_hub_download(S, "index.html", repo_type="space", revision=sha)).read()
C = {m.replace("qwen3rr:", ""): v["public"]["ndcg10"] for m, v in json.load(open("release/evals/rr_claim_nov2026.json")).items()}
col = "Claim set (independent)"; assert col not in [s[0] for s in res["sets"]]
res["sets"].append([col, "16 langs, 10 cand., public half"])
n = 0
for r in res["rows"]:
    r[col] = C.get(r["model"]); n += r[col] is not None
assert n == 4, n
OLD = 'Click a column to sort.</p>'
NEW = ('Click a column to sort.</p>\n<p class="muted"><b>Claim set (independent)</b>, added 2026-11-30: nDCG@10 on the public half of the '
       '<a href="https://huggingface.co/datasets/Horizon-Labs/multilingual-rerank-claim-set">multilingual rerank claim set</a> (16 languages, 10 '
       'graded candidates per query incl. hard negatives, written by model families we never used for training data). Only the models we scored '
       'on it are filled in; it is not part of "mean".</p>')
assert html.count(OLD) == 1; html = html.replace(OLD, NEW)
print(api.create_commit(S, [CommitOperationAdd("results.json", json.dumps(res, indent=1).encode()), CommitOperationAdd("index.html", html.encode())],
                        repo_type="space", parent_commit=sha, commit_message="Add independent claim-set column").oid)
