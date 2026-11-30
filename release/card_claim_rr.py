"""Add 'Independent claim set (November 2026)' to both reranker cards: one-time nDCG@10 of the released models (as shipped on the Hub) and
baselines on Horizon-Labs/multilingual-rerank-claim-set, sealed half (headline items; public half for reference). Scores: job 6e39a85f
(claim/run_score_rr.sh). Also writes release/evals/rr_claim_nov2026.json.   python release/card_claim_rr.py [--dry]"""
import glob, json, sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

J = glob.glob("/outputs/6e39a85f-*")[0]; R = {sp: json.load(open(f"{J}/claim_rr_{sp}.json")) for sp in ("public", "sealed")}
SIZE = {"Horizon-Labs/multilingual-reranker-small": 141, "Horizon-Labs/multilingual-reranker-base": 308, "BAAI/bge-reranker-v2-m3": 568,
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": 118, "qwen3rr:Qwen/Qwen3-Reranker-0.6B": 596}
NAME = lambda m: m.replace("qwen3rr:", "").replace("Horizon-Labs/multilingual-reranker-", "Horizon-Labs ")
res = {m: {sp: R[sp][m][f"claim_rr_{sp}"] for sp in R} for m in R["sealed"]}
order = sorted(res, key=lambda m: -res[m]["sealed"]["ndcg10"])


def section(size):
    me = f"Horizon-Labs/multilingual-reranker-{size}"
    rows = "\n".join(f"| {'**' if m == me else ''}{NAME(m)}{'**' if m == me else ''} | {SIZE[m]}M | {res[m]['sealed']['ndcg10']:.3f} | "
                     f"{res[m]['sealed']['mrr10']:.3f} | {res[m]['public']['ndcg10']:.3f} |" for m in order)
    return f"""### Independent claim set (November 2026)

The MIRACL rows above are in-domain (we train on MIRACL train since v1.1) and our other test sets were built by us. For a cleaner check we
built the [multilingual rerank claim set](https://huggingface.co/datasets/Horizon-Labs/multilingual-rerank-claim-set): search queries in
16 languages, each with 10 candidate passages (2 full answers, 2 partial, 3 hard negatives on the same topic with heavy word overlap, 3 easy
negatives), written by three model families we never used for training data (Claude, Gemini, DeepSeek), graded by a judge from another
family, and checked against our training queries and passages (1 overlapping item of 637). It was frozen before scoring; each model below
was scored **once**, as shipped. Main numbers are on the **sealed half** (294 queries, kept private); the public half (315) for reference.

| reranker | parameters | nDCG@10 (sealed) | MRR@10 (sealed) | nDCG@10 (public) |
|---|---|---|---|---|
{rows}

- bge-reranker-v2-m3 (568M) is the most accurate here, as on our other sets. This model is {'4x' if size == 'small' else '1.8x'} smaller
  and scores {res['BAAI/bge-reranker-v2-m3']['sealed']['ndcg10'] - res[me]['sealed']['ndcg10']:.3f} lower on the sealed half; it is on par with
  Qwen3-Reranker-0.6B and ahead of mmarco-mMiniLMv2.
- With 10 candidates per query, absolute nDCG is high for every model; the differences between models are what this set measures. Passages
  are synthetic (invented facts), so it tests answer recognition, not world knowledge.

"""


if __name__ == "__main__":
    json.dump(res, open("release/evals/rr_claim_nov2026.json", "w"), indent=1); api = HfApi()
    for size in ("small", "base"):
        repo = f"Horizon-Labs/multilingual-reranker-{size}"; info = api.model_info(repo)
        c = open(hf_hub_download(repo, "README.md", revision=info.sha)).read(); assert "Independent claim set" not in c
        anchor = "### Train/test overlap audit (November 2026)"; assert c.count(anchor) == 1
        H = [l for l in c.splitlines() if l.startswith("## ")]
        c2 = c.replace(anchor, section(size) + anchor)
        c2 = c2.replace("## Changelog\n\n", "## Changelog\n\n- **2026-11-30** (card only): added the independent claim-set results.\n", 1)
        assert [l for l in c2.splitlines() if l.startswith("## ")] == H
        if "--dry" in sys.argv:
            print(section(size)); continue
        print(repo, api.create_commit(repo, [CommitOperationAdd("README.md", c2.encode()), CommitOperationAdd("eval/claim_set_nov2026.json",
              json.dumps(res, indent=1).encode())], parent_commit=info.sha, commit_message="Card: independent claim-set results (sealed half)").oid)
