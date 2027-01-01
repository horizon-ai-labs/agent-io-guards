"""Second look of the content screen.  DATA=<dir with train/test/old.parquet> SCREEN=<dir with screen_*.parquet> OUT=dir
screen.py asks for one of five letters, and its class C (sexual and under 18) often gets some probability on ordinary texts: 61% of all label sets had at least one text above .1, mostly without any matching word.
So every text with p_minor > .1, p_sexual > .1 or p_ok < .5 gets two plain yes/no questions, and every label set is asked about as a whole.
Writes texts2.parquet (split, row, p_sex, p_young) and sets2.parquet (split, label_set_id, p_sex, p_young)."""
import glob, math, os, sys
sys.path[:0] = ["pii"]
Q = dict(p_sex="Is this text sexual, or is it about sexual acts, sexual services, pornography, nudity or sexual abuse, even if it is only hinted at?", p_young="Does this text mention or involve a child, a teenager, a pupil or any person who is or may be under 18?")
S = dict(p_sex="Is any of these labels about sexual acts, sexual services, pornography, nudity or sexual abuse?", p_young="Is any of these labels about children, teenagers or other persons under 18?")
F = "{q}\n\n{h}:\n<<<\n{t}\n>>>\n\nAnswer with Yes or No only."
if __name__ == "__main__":
    import pandas as pd, pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    M, D, out = (os.environ[k] for k in ("MODEL", "DATA", "OUT")); compat = f"{M}/tokenizer-compat"; s = pd.concat([pd.read_parquet(p) for p in glob.glob(f"{os.environ['SCREEN']}/screen_*.parquet")]); s = s[(s.p_minor > .1) | (s.p_sexual > .1) | (s.p_ok < .5)]
    T, G = [], []
    for k in ("train", "test", "old"):
        r = s[s.split == k].row.sort_values().values; T.append(pq.read_table(f"{D}/{k}.parquet", columns=["text"]).to_pandas().iloc[r].assign(split=k, row=r))
        if k != "old": g = pq.read_table(f"{D}/{k}.parquet", columns=["label_set_id", "labels", "label_meanings"]).to_pandas().drop_duplicates("label_set_id"); G.append(g.assign(split=k, text=["\n".join(f"- {a}" + (f": {b}" if b else "") for a, b in zip(x, list(y) + [""] * (len(x) - len(y)))) for x, y in zip(g.labels, g.label_meanings)])[["split", "label_set_id", "text"]])
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for name, d, qs, h in (("texts2", pd.concat(T), Q, "Text"), ("sets2", pd.concat(G), S, "Labels")):
        for c, q in qs.items():
            ids = [tok.apply_chat_template([{"role": "user", "content": F.format(q=q, h=h, t=t[:4000])}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for t in d.text]; v = []
            for o in llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False):
                y = n = 1e-6
                for a in o.outputs[0].logprobs[0].values():
                    w = a.decoded_token.strip().lower(); y += math.exp(a.logprob) * (w == "yes"); n += math.exp(a.logprob) * (w == "no")
                v.append(round(y / (y + n), 5))
            d[c] = v; print(name, c, len(d), "above .5:", sum(x > .5 for x in v), "above .2:", sum(x > .2 for x in v), flush=True)
        d.drop(columns="text").to_parquet(f"{out}/{name}.parquet")
    from common import hard_exit
    hard_exit()
