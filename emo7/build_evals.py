"""Product 30 (multilingual 7-class Ekman emotions, j-hartmann label set) evaluation: BRIGHTER (SemEval-2025 Task 11 track A,
brighter-dataset/BRIGHTER-emotion-categories, CC-BY-4.0, human multi-label annotations: anger, disgust, fear, joy, sadness, surprise;
no label = neutral) TEST splits of all 28 languages -> emo7/evals/brighter_<code>.parquet. EVAL ONLY: train/dev splits never used.
python emo7/build_evals.py"""
import os
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
R = "brighter-dataset/BRIGHTER-emotion-categories"; os.makedirs("emo7/evals", exist_ok=True)
langs = sorted({s.rfilename.split("/")[0] for s in HfApi().dataset_info(R).siblings if "/" in s.rfilename})
for l in langs:
    d = pd.read_parquet(hf_hub_download(R, f"{l}/test-00000-of-00001.parquet", repo_type="dataset"))
    d = d[["text", "anger", "disgust", "fear", "joy", "sadness", "surprise"]]; d.to_parquet(f"emo7/evals/brighter_{l}.parquet", index=False)
    print(l, len(d), {c: (None if d[c].isna().all() else round(float(d[c].mean()), 3)) for c in d.columns[1:]})
