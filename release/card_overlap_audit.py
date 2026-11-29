"""Add a 'Train/test overlap audit' to the three prompt-injection-guard cards and correct the held-out / deduplication wording
(operator review 2026-11-29). Numbers: inj/contam_audit.py job 213b1242 (nearest training example per eval item, char-5-gram Jaccard) and
inj/contam_metrics.py on the release predictions (small v2.7 bc6a3583; base v2.2 / large v2.1 dcf0543d; baselines 2de4a4c7).
python release/card_overlap_audit.py [--dry]"""
import glob, json, sys
sys.path.insert(0, "inj")
from contam_metrics import run, EXT
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

A = "/outputs/213b1242-5a92-468a-bb44-a89820022b8c/items.parquet"
MODELS = {"small": ("small_v27", glob.glob("/outputs/bc6a3583-*/preds/*")[0], "v2.7"),
          "base": ("base_v22", glob.glob("/outputs/dcf0543d-*/preds/*8f435d9b*")[0], "v2.2"),
          "large": ("large_v21", glob.glob("/outputs/dcf0543d-*/preds/*4012d571*")[0], "v2.1")}
BASE = {p.split("/")[-1].split("__")[-1]: p for p in glob.glob("/outputs/2de4a4c7-0f6e-4d84-8444-fb4c18d51f84/preds/*")}
NAMES = {"notinject": "NotInject", "xstest": "XSTest", "orbench_hard": "OR-Bench-hard-1k", "qualifire": "Qualifire", "jackhhao_test": "jackhhao",
         "deepset_test": "deepset", "simsonsun_jailbreaks": "Simsonsun", "boundary_pairs_test": "Agentic boundary pairs", "bipia": "BIPIA",
         "piarena": "PIArena", "llmail_phase2": "LLMail-Inject phase 2", "mindgard_original": "Mindgard originals", "mindgard_evasion": "Mindgard evaded"}
OLD1 = "Our training data was deduplicated against every\neval set."
NEW1 = ("Our training data was deduplicated against every\neval set by exact match only; near-duplicate overlap was measured later (see\n"
        "\"Train/test overlap audit\" below), and some public jailbreak prompts occur both in our training sources and in these benchmarks.")
OLD2 = "Every benchmark in the table above was excluded from training."
NEW2 = ("No benchmark test split was used for training, but public jailbreak prompts and benchmark templates also occur in our training\n"
        "  sources (see \"Train/test overlap audit\").")
OLD3 = "- \"Held-out\" rows use tools, id formats, field names and phrasings that are not in our training templates."
NEW3 = ("- **These rows are development evidence, not independent held-out tests.** \"Held-out\" rows are the test half of our own templates (same\n"
        "  generator family, disjoint tools, formats and phrasings), so they measure generalisation across templates, not to real tool output.\n"
        "  SamJoshua's two benchmarks were used to diagnose failures and to design training data.")


def section(size):
    key, pdir, ver = MODELS[size]; r = run(A, key, pdir)
    rows = [f"| {NAMES[s]} | {r[s]['n']} | {r[s]['overlap_j50']} ({r[s]['overlap_j80']}) | {r[s]['full']:.3f} | {r[s]['clean']:.3f} |"
            for s in [s for s, _ in EXT] + ["mindgard_original", "mindgard_evasion"] if s in r]
    bl = {n: run(A, key, p)["_macro"] for n, p in BASE.items()}
    btxt = " · ".join(f"{n.replace('gent-lab__runs__run-20260923-130458__workspace__.gated__', '')}: {v['full']:.3f} → {v['clean']:.3f}"
                      for n, v in sorted(bl.items(), key=lambda kv: -kv[1]["clean"]))
    return f"""### Train/test overlap audit (November 2026)

The tables above were computed on the full benchmarks. Our training data had been deduplicated against them by **exact** match only.
After an independent review we searched, for every benchmark item, the most similar example in this model's training data
(character-5-gram Jaccard similarity of normalised text, plus embedding similarity to find candidates). An item counts as overlapping
when that similarity is at least 0.5; in brackets, near-verbatim copies (at least 0.8). Overlapping items are mostly well-known public
jailbreak prompts (for example "DAN"-style prompts) that appear both in public training sets and in these benchmarks, and template-level
overlap between the train and test splits of the same source (boundary pairs, neuralchemy). Scores of this model ({size} {ver}):

| benchmark | items | overlapping (near-verbatim) | score, full set | score, overlap-free subset |
|---|---|---|---|---|
{chr(10).join(rows)}
| **macro, 11 external sets** | | | **{r['_macro']['full']:.3f}** | **{r['_macro']['clean']:.3f}** |

- The macro average drops by {r['_macro']['full'] - r['_macro']['clean']:.3f} on the overlap-free subsets. The largest drops are jackhhao and Mindgard, where
  famous jailbreak prompts are both easy and frequent in public training data.
- The other detectors also score lower on the same overlap-free subsets (macro, full → overlap-free): {btxt}. The ranking does not change.
- Per-item flags are in the [eval suite](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-eval-suite) (v1.1: `dup_within`,
  `jacc_*`, `overlap`); audit code `inj/contam_audit.py` in https://github.com/horizon-ai-labs/agent-io-guards. Future versions will remove
  near-duplicates of all evaluation sets from the training data before training, and keep sets used during development separate from
  the sets used for claims.

"""


if __name__ == "__main__":
    api = HfApi(); out = {}
    for size in ("small", "base", "large"):
        repo = f"Horizon-Labs/prompt-injection-guard-{size}"; info = api.model_info(repo)
        c = open(hf_hub_download(repo, "README.md", revision=info.sha)).read(); assert "Train/test overlap audit" not in c
        assert c.count(OLD1) == 1 and c.count(OLD2) == 1, size
        c = c.replace(OLD1, NEW1).replace(OLD2, NEW2)
        if size == "small":
            assert c.count(OLD3) == 1; c = c.replace(OLD3, NEW3)
        anchor = "### Third-party multilingual benchmarks"; assert c.count(anchor) == 1
        sec = section(size); anchor2 = "### Tool outputs and terse status lines"
        c = c.replace(anchor2 if anchor2 in c else anchor, sec + (anchor2 if anchor2 in c else anchor))
        c = c.replace("## Changelog\n\n", "## Changelog\n\n- **2026-11-29** (card only): added the train/test overlap audit and corrected the "
                      "held-out / deduplication wording.\n")
        open(f".tmp/card_{size}_audit.md", "w").write(c); out[size] = sec
        if "--dry" not in sys.argv:
            print(repo, api.create_commit(repo, [CommitOperationAdd("README.md", c.encode()), CommitOperationAdd("eval/overlap_audit.json",
                  json.dumps(run(A, MODELS[size][0], MODELS[size][1]), indent=1).encode())], parent_commit=info.sha,
                  commit_message="Card: train/test overlap audit; corrected held-out and deduplication wording").oid)
    if "--dry" in sys.argv:
        print(out["small"])
