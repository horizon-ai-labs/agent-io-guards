"""Org card: add the Review Stars row after Multilingual Sentiment.  python release/stars/orgcard_add.py"""
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
api = HfApi(); S = "Horizon-Labs/README"; sha = api.space_info(S).sha
t = open(hf_hub_download(S, "README.md", repo_type="space", revision=sha)).read()
lines = t.split("\n"); i = next(k for k, l in enumerate(lines) if l.startswith("| **Multilingual Sentiment**"))
assert "review-stars" not in t
lines.insert(i + 1, "| **Multilingual Review Stars** | 1-5 star rating of product, hotel, app and book reviews in ~35 languages; same labels as nlptown's model "
                    "| [small](https://huggingface.co/Horizon-Labs/multilingual-review-stars-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-review-stars-base) |")
t = "\n".join(lines); open("release/orgcard/README.md", "w").write(t)
print(api.create_commit(S, [CommitOperationAdd("README.md", t.encode())], repo_type="space", parent_commit=sha, commit_message="Add Multilingual Review Stars").oid)
