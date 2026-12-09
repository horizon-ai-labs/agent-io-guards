"""prompt-injection-eval-suite card: '9 open detectors' -> current row count of the leaderboard (12 after the 2026-12-09 submissions).
python release/evalsuite_count_fix.py"""
import json
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
api = HfApi(); D = "Horizon-Labs/prompt-injection-eval-suite"; sha = api.dataset_info(D).sha
n = len(json.load(open(hf_hub_download("Horizon-Labs/prompt-injection-leaderboard", "results.json", repo_type="space")))["rows"])
t = open(hf_hub_download(D, "README.md", repo_type="dataset", revision=sha)).read(); old = "Results for 9 open detectors"; assert t.count(old) == 1
t = t.replace(old, f"Results for {n} open detectors (including external submissions)")
print(n, api.create_commit(D, [CommitOperationAdd("README.md", t.encode())], repo_type="dataset", parent_commit=sha,
                           commit_message=f"Card: leaderboard now lists {n} detectors").oid)
