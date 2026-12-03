"""Eval-suite card: point to the independent prompt-injection claim set (README only). python release/evalsuite_seealso_claim.py"""
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

R = "Horizon-Labs/prompt-injection-eval-suite"
OLD = "Results for 9 open detectors: [Prompt Injection Detector Leaderboard](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard)."
NEW = OLD + """

**See also:** the [prompt-injection claim set](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set) (November 2026),
an evaluation-only set in 12 languages written by model families we never used for training data, with a sealed half kept private. Unlike
this suite (public benchmarks, some of which overlap with public training data), it was frozen before any model was scored on it."""
api = HfApi(); info = api.dataset_info(R); c = open(hf_hub_download(R, "README.md", repo_type="dataset", revision=info.sha)).read()
assert c.count(OLD) == 1 and "prompt-injection-claim-set" not in c
print(api.create_commit(R, [CommitOperationAdd("README.md", c.replace(OLD, NEW).encode())], repo_type="dataset", parent_commit=info.sha,
                        commit_message="README: see also the independent claim set").oid)
