"""Long-document development sets: MLDR (Shitao/MLDR, MIT; Wikipedia, mC4 and Wudao pages, questions by GPT-3.5: evaluation only), DEV split, 60 queries per language, 1 relevant + 7 other documents each.
python rerank/build_evals_long.py -> rerank/evals_long/mldr_<lang>.parquet. The test split (mteb/MultiLongDocReranking) is kept for the release gate."""
import gzip, json, os, random
import pandas as pd
from huggingface_hub import hf_hub_download
os.makedirs("rerank/evals_long", exist_ok=True)
for l in "ar de en es fr hi it ja ko pt ru th zh".split():
    x = [json.loads(z) for z in gzip.open(hf_hub_download("Shitao/MLDR", f"mldr-v1.0-{l}/dev.jsonl.gz", repo_type="dataset", revision="d67138e705d963e346253a80e59676ddb418810a"), "rt")]; random.Random(0).shuffle(x); rows = []
    for r in x[:60]:
        d = [(z["text"], int(k == "positive_passages")) for k in ("positive_passages", "negative_passages") for z in r[k]]; random.Random(1).shuffle(d)
        rows.append((r["query_id"], r["query"], [t for t, _ in d], [y for _, y in d]))
    pd.DataFrame(rows, columns=["qid", "query", "docs", "rels"]).to_parquet(f"rerank/evals_long/mldr_{l}.parquet"); print(l, len(rows))
