"""Qwen3.8-27B (vLLM) teacher for Product 30: which emotion does the writer mainly express? One digit: 0 neutral / no clear emotion,
1 anger, 2 disgust, 3 fear, 4 joy, 5 sadness, 6 surprise; the 7-class distribution comes from the first-token logprobs.
Eval:  python emo7/teacher_emo7.py eval OUT.json EVAL_DIR      (same metrics as emo7/eval_emo7.py)
Label: LABEL_IN=in.parquet LABEL_OUT=out.parquet [SHARD=i NSHARD=n] python emo7/teacher_emo7.py label  (adds p_neutral ... p_surprise)"""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C7 = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]
PROMPT = """Text:
<<<
{t}
>>>

Which emotion does the writer of this text mainly express?
0 = neutral / no clear emotion, 1 = anger, 2 = disgust, 3 = fear, 4 = joy, 5 = sadness, 6 = surprise.
Answer with one digit only."""


def score(llm, texts):
    from vllm import SamplingParams
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(t=t[:2000])}] for t in texts], SamplingParams(temperature=0, max_tokens=1, logprobs=20),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    R = []
    for o in outs:
        p = np.zeros(7)
        for v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).values():
            t = v.decoded_token.strip()
            if len(t) == 1 and t in "0123456":
                p[int(t)] += math.exp(v.logprob)
        R.append(p / p.sum() if p.sum() > 0 else np.full(7, 1 / 7))
    return np.array(R)


def finish():
    import psutil  # vLLM's EngineCore child outlives os._exit and keeps the job alive until max_hours
    for c in psutil.Process().children(recursive=True):
        c.kill()
    os._exit(0)


if __name__ == "__main__":
    import pandas as pd
    from vllm import LLM
    llm = LLM(os.environ.get("MODEL", "Qwen/Qwen3.8-27B-FP8"), max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=512,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})
    if sys.argv[1] == "eval":
        from eval_emo7 import auc, summarise, E6
        out, ev = sys.argv[2:4]; res = {}
        for p in sorted(glob.glob(f"{ev}/*.parquet")):
            df = pd.read_parquet(p); P = score(llm, df.text.astype(str).tolist()); k = os.path.basename(p)[:-8]
            avail = [e for e in E6 if not df[e].isna().any()]; S = {e: P[:, C7.index(e)] for e in avail}
            aucs = {e: a for e in avail if (a := auc(df[e].values, S[e])) is not None}
            G = df[avail].values.astype(bool); top = np.stack([S[e] for e in avail], 1).argmax(1); has = G.any(1)
            res[k] = dict(n=len(df), aucs=aucs, macro_auc=float(np.mean(list(aucs.values()))), emo_auc=auc(G.any(1), 1 - P[:, 0]),
                          hit=float(G[has, top[has]].mean())); print(k, {a: b for a, b in res[k].items() if a != "aucs"}, flush=True)
        res.update(summarise(res)); print({k: v for k, v in res.items() if k.startswith("_")}, flush=True); json.dump(res, open(out, "w"), indent=1)
    else:
        df = pd.read_parquet(os.environ["LABEL_IN"]); i, n = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
        df = df.iloc[i::n].reset_index(drop=True); R = []
        for s in range(0, len(df), 20000):
            R.append(score(llm, df.text.iloc[s:s + 20000].tolist())); print(f"{s + len(R[-1])}/{len(df)}", flush=True)
        R = np.concatenate(R)
        for k, c in enumerate(C7):
            df[f"p_{c}"] = R[:, k]
        df.to_parquet(os.environ["LABEL_OUT"], index=False); print("wrote", len(df), flush=True)
    finish()
