"""2026-12-11: one 'See also' line before the first '## ' section of related cards (sentiment -> review stars; GoEmotions -> basic emotions).
README only.  python release/crosslink_dec11.py [--dry]"""
import sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
api = HfApi()
LINK = {"multilingual-sentiment": "See also: [multilingual-review-stars-base](https://huggingface.co/Horizon-Labs/multilingual-review-stars-base) "
                                  "for 1-5 star ratings of reviews (same labels as nlptown's model).",
        "multilingual-emotions": "See also: [multilingual-basic-emotions-base](https://huggingface.co/Horizon-Labs/multilingual-basic-emotions-base) "
                                 "for the 6 basic emotions + neutral (same labels as j-hartmann's English model)."}
for fam, line in LINK.items():
    for size in ("small", "base"):
        R = f"Horizon-Labs/{fam}-{size}"; sha = api.model_info(R).sha
        t = open(hf_hub_download(R, "README.md", revision=sha)).read()
        if line in t:
            print(R, "already"); continue
        body_start = t.index("\n---", 3) + 4; i = t.index("\n## ", body_start)
        t2 = t[:i] + "\n" + line + "\n" + t[i:]
        if "--dry" in sys.argv:
            print(R, t2[i - 200:i + 260]); continue
        print(R, api.create_commit(R, [CommitOperationAdd("README.md", t2.encode())], parent_commit=sha, commit_message="Card: see-also link").oid[:8])
