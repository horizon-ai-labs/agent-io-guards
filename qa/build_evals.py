"""Product 31 (multilingual extractive QA) evaluation sets -> qa/evals/*.parquet (id, context, question, answers: list[str]; empty = no answer).
EVAL ONLY. xquad_<lang> (google/xquad, 12 languages, 1,190 each, CC-BY-SA-4.0); mlqa_<lang> (facebook/mlqa test, same-language
context+question, 7 languages, 1,500 sampled each, CC-BY-SA-3.0); tydiqa_dev (TyDi QA GoldP dev, 9 languages, Apache-2.0 - SAME
DISTRIBUTION as our TyDi QA training data, reported as in-domain); squad2_dev_en (rajpurkar/squad_v2 validation, 3,000 sampled incl.
unanswerable, CC-BY-SA-4.0). Reads the Hub's parquet files (refs/convert/parquet where needed; no `datasets`).   python qa/build_evals.py OUT_DIR"""
import os, sys
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
out = sys.argv[1]; os.makedirs(out, exist_ok=True); api = HfApi()


class D(dict):
    def shuffle(self, seed):
        return D(self.df.sample(frac=1, random_state=seed))

    def select(self, r):
        return D(self.df.iloc[list(r)])

    def __init__(self, df):
        super().__init__({c: df[c].tolist() for c in df.columns}); self.df = df


def load_dataset(repo, cfg=None, split="test", **kw):
    fs = [f.path for f in api.list_repo_tree(repo, repo_type="dataset", revision="refs/convert/parquet", recursive=True)
          if f.path.endswith(".parquet") and (cfg is None or f.path.startswith(cfg + "/")) and f"/{split}/" in f.path]
    df = pd.concat([pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision="refs/convert/parquet")) for f in sorted(fs)], ignore_index=True)
    return D(df)


def save(name, d):
    df = pd.DataFrame(dict(id=d["id"], context=d["context"], question=d["question"], answers=[list(a["text"]) for a in d["answers"]]))
    df.to_parquet(f"{out}/{name}.parquet", index=False); print(name, len(df), "unanswerable", int((df.answers.map(len) == 0).sum()), flush=True)


for l in ["ar", "de", "el", "en", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh"]:
    save(f"xquad_{l}", load_dataset("google/xquad", f"xquad.{l}", split="validation"))
for l in ["en", "de", "es", "ar", "hi", "vi", "zh"]:
    d = load_dataset("facebook/mlqa", f"mlqa.{l}.{l}", split="test").shuffle(seed=0).select(range(1500)); save(f"mlqa_{l}", d)
d = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="validation")
df = pd.DataFrame(dict(id=d["id"], context=d["context"], question=d["question"], answers=[list(a["text"]) for a in d["answers"]]))
df["lang"] = df.id.str.split("-").str[0]; df.to_parquet(f"{out}/tydiqa_dev.parquet", index=False); print("tydiqa_dev", len(df), df.lang.value_counts().to_dict())
save("squad2_dev_en", load_dataset("rajpurkar/squad_v2", "squad_v2", split="validation").shuffle(seed=0).select(range(3000)))
