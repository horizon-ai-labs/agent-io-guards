"""zeroshot-large card: note the community fine-tune that leads our zero-shot leaderboard (numbers from our re-run, jobs 3b8ef999 + 408bf43b).
README only. python release/zs_large_derivative_note.py"""
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
R = "Horizon-Labs/multilingual-zeroshot-large"; api = HfApi(); info = api.model_info(R)
c = open(hf_hub_download(R, "README.md", revision=info.sha)).read(); anchor = "### Train/test overlap audit (November 2026)"
assert c.count(anchor) == 1 and "classify-500m" not in c
NOTE = """### Community fine-tune

[minimodels-ai/classify-500m](https://huggingface.co/minimodels-ai/classify-500m) (Apache-2.0) is fine-tuned from this model with additional
intent data (MINDS-14, Bitext customer-support sets, MultiNLI/SNLI/WANLI; decontamination against our eval sets is described in its
submission). In our own re-run with the same script and files (December 2026) it scores higher on intents (macro over MASSIVE, MTOP,
Banking77, CLINC150: 0.604 vs 0.565 for this model) and on XNLI (0.842 vs 0.800), and slightly lower on topics (SIB-200 0.817 vs 0.834,
AG News 0.794 vs 0.813). If your labels are intents, try it. Details: [zero-shot leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard).

"""
c2 = c.replace(anchor, NOTE + anchor)
print(api.create_commit(R, [CommitOperationAdd("README.md", c2.encode())], parent_commit=info.sha, commit_message="Card: note community fine-tune (classify-500m)").oid)
