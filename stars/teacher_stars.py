"""Qwen3.8-27B (vLLM) as the teacher for Product 29 (1-5 star review rating). One prompt per text; the answer is one digit:
0 = not a user review, 1-5 = the star rating the writer would most likely give. From the top-20 logprobs of the first token:
p_review = 1 - P(0) (normalised over 0-5) and the star distribution p1..p5 (normalised over 1-5).
Eval:  python stars/teacher_stars.py eval OUT.json EVAL_DIR          (stars/evals; accuracy, off-by-one, MAE of expected stars)
Label: LABEL_IN=in.parquet LABEL_OUT=out.parquet [SHARD=i NSHARD=n] python stars/teacher_stars.py label  (adds p_review, p1..p5)"""
import glob, json, math, os, sys
import numpy as np

PROMPT = """Text:
<<<
{t}
>>>

Is this text a review in which a customer or user gives their own opinion of a product, service, place, app, book, film or game?
If not, answer 0. If it is, answer the star rating from 1 (very bad) to 5 (excellent) that the writer most likely gave.
Answer with one digit only."""


def score(llm, texts):
    from vllm import SamplingParams
    msgs = [[{"role": "user", "content": PROMPT.format(t=t[:3000])}] for t in texts]
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1, logprobs=20), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    R = []
    for o in outs:
        p = np.zeros(6)
        for v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).values():
            t = v.decoded_token.strip()
            if len(t) == 1 and t in "012345":
                p[int(t)] += math.exp(v.logprob)
        s = p.sum(); st = p[1:] / p[1:].sum() if p[1:].sum() > 0 else np.full(5, .2)
        R.append([1 - p[0] / s if s > 0 else 0.5] + st.tolist())
    return np.array(R)


def metrics(stars, P):
    stars = np.asarray(stars); pred = P.argmax(1) + 1; exp = P @ np.arange(1, 6)
    return dict(n=len(stars), acc=float((pred == stars).mean()), acc1=float((abs(pred - stars) <= 1).mean()), mae=float(abs(exp - stars).mean()))


if __name__ == "__main__":
    import pandas as pd
    from vllm import LLM
    llm = LLM(os.environ.get("MODEL", "Qwen/Qwen3.8-27B-FP8"), max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=512,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})
    if sys.argv[1] == "eval":
        out, ev = sys.argv[2:4]; res = {}
        for p in sorted(glob.glob(f"{ev}/*.parquet")):
            df = pd.read_parquet(p); R = score(llm, df.text.tolist()); k = os.path.basename(p)[:-8]
            res[k] = dict(metrics(df.stars, R[:, 1:]), p_review=float(R[:, 0].mean())); print(k, res[k], flush=True)
        for m in ("acc", "acc1", "mae"):
            res[f"_mean_{m}"] = float(np.mean([v[m] for k, v in res.items() if not k.startswith("_")]))
        print({k: v for k, v in res.items() if k.startswith("_")}, flush=True); json.dump(res, open(out, "w"), indent=1)
    else:
        df = pd.read_parquet(os.environ["LABEL_IN"]); i, n = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
        df = df.iloc[i::n].reset_index(drop=True); R = []
        for s in range(0, len(df), 20000):
            R.append(score(llm, df.text.iloc[s:s + 20000].tolist())); print(f"{s + len(R[-1])}/{len(df)}", flush=True)
        R = np.concatenate(R); df["p_review"] = R[:, 0]
        for k in range(5):
            df[f"p{k + 1}"] = R[:, k + 1]
        df.to_parquet(os.environ["LABEL_OUT"], index=False); print("wrote", len(df), flush=True)
    import psutil  # vLLM's EngineCore child outlives os._exit and kept jobs alive until max_hours (2026-12-11): kill children first
    for c in psutil.Process().children(recursive=True):
        c.kill()
    os._exit(0)
