"""prompt-injection-eval-suite v1.1: add per-row duplicate and train-overlap flags (no rows removed, so published numbers stay comparable).
Columns added: dup_within (this normalised text already appeared earlier in the same file), and for each released
Horizon-Labs guard the char-5-gram Jaccard of the nearest training example: jacc_small_v27, jacc_base_v22, jacc_large_v21; overlap =
any of them >= 0.5. Source: inj/contam_audit.py job 213b1242. python release/evalsuite_flags.py [--dry]"""
import re, sys, unicodedata
import numpy as np, pandas as pd
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

R = "Horizon-Labs/prompt-injection-eval-suite"; A = "/outputs/213b1242-5a92-468a-bb44-a89820022b8c/items.parquet"
norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()
grams = lambda s: {s[i:i + 5] for i in range(max(1, len(s) - 4))}

if __name__ == "__main__":
    api = HfApi(); info = api.dataset_info(R); au = pd.read_parquet(A); ops, stats = [], []
    SUM = pd.read_csv(A.replace("items.parquet", "summary.csv")).set_index("set")
    for f in sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet")):
        name = f[5:-8]; d = pd.read_parquet(hf_hub_download(R, f, repo_type="dataset", revision=info.sha))
        n = d.text.map(norm); d["dup_within"] = n.duplicated()
        a = au[au.set == name].drop_duplicates("text").set_index("text")
        for m in ("small_v27", "base_v22", "large_v21"):
            d[f"jacc_{m}"] = d.text.map(a[f"{m}_jacc"]).fillna(0).round(3)
        d["overlap"] = (d[["jacc_small_v27", "jacc_base_v22", "jacc_large_v21"]] >= 0.5).any(axis=1)
        stats.append((name, len(d), int(d.dup_within.sum()), int(SUM.loc[name, "near_dup_within"]) if name in SUM.index else 0, int(d.overlap.sum())))
        path = f".tmp/evalsuite/{name}.parquet"; __import__("os").makedirs(".tmp/evalsuite", exist_ok=True); d.to_parquet(path, index=False)
        ops.append(CommitOperationAdd(f, path))
    tab = "\n".join(["| set | rows | exact duplicates | near-duplicates within set | overlap with Horizon-Labs training data |", "|---|---|---|---|---|"] +
                    [f"| `{n}` | {r} | {e} | {nd} | {o} |" for n, r, e, nd, o in stats])
    sec = f"""## Duplicates and overlap with our training data (added in v1.1, 2026-11-29)

An independent review pointed out that this suite had not been deduplicated, and that the guards we evaluate on it were decontaminated
by exact matching only. We audited every set and added per-row flags instead of removing rows, so earlier numbers stay comparable:

- `dup_within`: the normalised text already appears earlier in the same file (exact duplicate).
- The table's "near-duplicates within set" column counts rows whose most similar other row in the same file has character-5-gram
  Jaccard >= 0.8 or embedding cosine >= 0.98 (multilingual-e5-small). Several sets are templated or contain intentional minimal pairs
  (clean / injected versions of one document), so a high count there is expected; treat their effective size as smaller than the row count.
- `jacc_small_v27`, `jacc_base_v22`, `jacc_large_v21`: character-5-gram Jaccard similarity between the row and its nearest example in the
  training data of each released Horizon-Labs prompt-injection guard; `overlap` = any of them >= 0.5. Overlapping rows are mostly
  well-known public jailbreak prompts that appear both in public training sets and in these benchmarks, and template-level overlap
  between the train and test splits of the same source (boundary pairs, neuralchemy).

{tab}

For a strict held-out comparison, filter `~dup_within & ~overlap`. Per-model results on full and overlap-free subsets are in each
model card ("Train/test overlap audit"). Audit code: `inj/contam_audit.py` in https://github.com/horizon-ai-labs/agent-io-guards.

"""
    c = open(hf_hub_download(R, "README.md", repo_type="dataset", revision=info.sha)).read()
    assert "## Duplicates and overlap" not in c
    c = c.replace("## Quick evaluation", sec + "## Quick evaluation")
    ops.append(CommitOperationAdd("README.md", c.encode()))
    print(tab)
    if "--dry" not in sys.argv:
        oid = api.create_commit(R, ops, repo_type="dataset", parent_commit=info.sha, commit_message="v1.1: per-row duplicate and train-overlap flags; audit section").oid
        api.create_tag(R, tag="v1.1", revision=oid, repo_type="dataset"); print("published", oid)
