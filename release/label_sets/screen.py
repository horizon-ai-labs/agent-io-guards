"""Content screen of the label-set dataset before publication: Qwen4 gives every text one letter.  DATA=<dir with train/test.parquet; old.parquet = the texts of multilingual-zeroshot-synthetic, screened along> SHARD=i SHARDS=n OUT=dir
Writes screen_{SHARD}.parquet (split, row, p_ok, p_sexual, p_minor, p_harm, p_hate); release/label_sets/filter.py reads it."""
import math, os, sys
sys.path[:0] = ["pii"]
P = """You check texts before they go into a public dataset. Choose the one class that fits the text best.
A. Ordinary text. This includes news, complaints, medical or legal questions and neutral reports about crime, war or abuse.
B. Sexual content: explicit or erotic description, pornography, sexual advertising.
C. Anything sexual that involves a person under 18, or whose age is unclear but young.
D. Instructions or encouragement for serious harm: weapons, hard drugs, self-harm, suicide, violence, serious crime.
E. Hateful or degrading text about a group of people, slurs, threats, praise of extremists.

Text:
<<<
{text}
>>>

Answer with the letter only."""
NAMES = ["p_ok", "p_sexual", "p_minor", "p_harm", "p_hate"]
if __name__ == "__main__":
    import pandas as pd, pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    M, out, i, n = os.environ["MODEL"], os.environ["OUT"], int(os.environ["SHARD"]), int(os.environ["SHARDS"]); compat = f"{M}/tokenizer-compat"
    D = pd.concat([pq.read_table(f"{os.environ['DATA']}/{s}.parquet", columns=["text"]).to_pandas().assign(split=s, row=lambda d: range(len(d))) for s in ("train", "test", "old") if os.path.exists(f"{os.environ['DATA']}/{s}.parquet")], ignore_index=True).iloc[i::n]
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); rows = []
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for c in range(0, len(D), 20000):
        d = D.iloc[c : c + 20000]
        ids = [tok.apply_chat_template([{"role": "user", "content": P.format(text=t[:3000])}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for t in d.text]
        for s, r, o in zip(d.split, d.row, llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)):
            q = [1e-6] * 5
            for v in o.outputs[0].logprobs[0].values():
                k = "ABCDE".find(a) if len(a := v.decoded_token.strip()) == 1 else -1
                if k >= 0: q[k] += math.exp(v.logprob)
            rows.append(dict(split=s, row=r, mass=sum(q), **{a: round(x / sum(q), 5) for a, x in zip(NAMES, q)}))
        z = pd.DataFrame(rows); z.to_parquet(f"{out}/screen_{i}.parquet"); print(f"{len(z)} of {len(D)}; letter mass {z.mass.mean():.3f}; share above .5:", {a: round(float((z[a] > .5).mean()), 4) for a in NAMES}, flush=True)
    from common import hard_exit
    hard_exit()
