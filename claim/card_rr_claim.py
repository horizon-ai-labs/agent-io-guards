"""Publish the reranker claim set: public half -> Horizon-Labs/multilingual-rerank-claim-set (public dataset), sealed half -> PRIVATE
Horizon-Labs/multilingual-rerank-claim-set-sealed (used once per release for card claims).
python claim/card_rr_claim.py FINAL_DIR [--dry]"""
import json, sys
from huggingface_hub import HfApi, CommitOperationAdd

D = sys.argv[1]; M = json.load(open(f"{D}/manifest.json")); PUB, SEAL = "Horizon-Labs/multilingual-rerank-claim-set", "Horizon-Labs/multilingual-rerank-claim-set-sealed"
p = M["public"]
CARD = f"""---
license: other
license_name: horizon-labs-evaluation-only
license_link: LICENSE
task_categories:
- text-ranking
language: [en, de, fr, es, pt, it, nl, pl, ru, ja, zh, ko, ar, hi, tr, id]
tags: [reranking, retrieval, multilingual, evaluation, benchmark, rag]
size_categories: [n<1K]
pretty_name: Multilingual rerank claim set (independent)
---

# Multilingual rerank claim set

An **evaluation-only** benchmark for multilingual rerankers in 16 languages. Each item is a search query with 10 candidate passages and
graded relevance: 2 passages that fully answer the query (grade 2), 2 that answer it partly or indirectly (grade 1), 3 **hard negatives**
on the same topic that share many words with the query but do not answer it, and 3 easy negatives from the same domain (grade 0).
Passages are shuffled. Metric: nDCG@10 over the 10 candidates.

We built it because the usual test sets do not let us make clean claims about our own rerankers: since v1.1 they train on MIRACL train
(so MIRACL dev is in-domain), our other test sets were built by us, and our training queries and teacher scores come from Qwen models.

- **Different generators.** Written by Anthropic Claude Sonnet 5.5, Google Gemini 3.8 Flash and DeepSeek V4 Pro (no Qwen), across 12
  domains and 8 query types (keyword queries, factual and how-to questions, product search, comparisons, two-condition questions, ...).
- **Cross-family check.** A judge from a different family graded every passage. Items where it disagrees (a grade-2 passage judged
  irrelevant, or a negative judged a full answer) are kept but flagged (`judge_agrees = False`) and excluded from the headline subset.
- **Checked against our training data.** Items whose query or any fully relevant passage has character-5-gram Jaccard >= 0.5 to our
  reranker training queries or passages are flagged (`overlap_train`): {M['overlap_train']} of {M['final']}.
- **Frozen before scoring**; sha256 of every file in `manifest.json`. **Sealed half** kept private: this repository holds the public half
  ({p['items']} items, {p['headline']} in the headline subset).

Columns: `qid`, `query`, `docs` (10 passages), `rels` (grades), `kinds` (full / partial / hard / easy), `lang`, `domain`, `qtype`,
`generator`, `judge`, `judge_grades`, `judge_agrees`, `query_train_jacc`, `passage_train_jacc`, `overlap_train`, `headline`.
Headline items by language: {p['by_lang']}.

```python
from datasets import load_dataset
ds = load_dataset("{PUB}", split="test").filter(lambda r: r["headline"])
```

## Limitations

- Synthetic passages with invented facts: they test whether a reranker recognises an answer, not world knowledge or real web noise.
- 10 candidates per query, so absolute nDCG is higher than in full-corpus retrieval; compare models, not numbers across benchmarks.
- Labels are by construction plus one cross-family judge, not human annotation.

## License and terms

Evaluation only. You may use, share and publish results, including commercially, with attribution. **Do not use it to train or fine-tune
models** (it was generated with commercial models whose terms restrict this, and training on a benchmark defeats its purpose).
Generation code: `claim/gen_rr_claim.py` in https://github.com/horizon-ai-labs/agent-io-guards.
"""
LIC = open(__file__.replace("card_rr_claim.py", "card_claim.py")).read().split('LIC = """', 1)[1].split('"""', 1)[0]

if __name__ == "__main__":
    print(CARD[:2500])
    if "--dry" not in sys.argv:
        api = HfApi()
        api.create_repo(PUB, repo_type="dataset", exist_ok=True)
        api.create_commit(PUB, [CommitOperationAdd("data/test.parquet", f"{D}/public.parquet"), CommitOperationAdd("README.md", CARD.encode()),
                                CommitOperationAdd("LICENSE", LIC.encode()), CommitOperationAdd("manifest.json", json.dumps({k: v for k, v in M.items() if k != "sealed"}
                                | {"sealed": {k: M["sealed"][k] for k in ("items", "headline", "sha256")}}, indent=1).encode())],
                          repo_type="dataset", commit_message="Multilingual rerank claim set v1.0 (public half)")
        api.create_tag(PUB, tag="v1.0", repo_type="dataset")
        api.create_repo(SEAL, repo_type="dataset", private=True, exist_ok=True)
        api.create_commit(SEAL, [CommitOperationAdd("data/test.parquet", f"{D}/sealed.parquet"), CommitOperationAdd("manifest.json", json.dumps(M, indent=1).encode()),
                                 CommitOperationAdd("README.md", b"Sealed half of Horizon-Labs/multilingual-rerank-claim-set. Private: used once per release for card claims.\n")],
                          repo_type="dataset", commit_message="Sealed half v1.0")
        print("published", PUB, SEAL)
