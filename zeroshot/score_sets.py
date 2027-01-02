"""Yes/no answers for texts of the one-choice label sets: the teacher of gen_multi.py is asked its question (P_YES) for every label of a text, so that the several-label training data covers thousands of questions instead of 13.
Env: MODEL, IN = one-choice train.parquet, OUT, SHARD, NSHARD, TEXTS (per shard).  -> OUT/multi_sets{SHARD}.parquet, rows like gen_multi.py (src "written", so that run_multi_data.sh screens every text)"""
import math, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
from gen_multi import P_YES


def rows(path, sh, ns, texts, per_set=4):
    """up to per_set texts of every set with 3 to 25 labels, in random order, one shard of them"""
    d = pd.read_parquet(path, columns=["label_set_id", "text", "labels", "label_meanings", "hypothesis_template", "kind", "label_language"]); n = d.labels.map(len); d = d[(n >= 3) & (n <= 25)].sample(frac=1, random_state=21)
    d = d[d.groupby("label_set_id").cumcount() < per_set].drop_duplicates(["label_set_id", "text"]).iloc[sh::ns].head(texts)
    return [dict(kind=r.kind, style="one-choice set", label_lang=r.label_language, labels=list(r.labels), means=(list(r.label_meanings) if len(r.label_meanings) == len(r.labels) else [""] * len(r.labels)), template=r.hypothesis_template or "", sid=f"s{r.label_set_id}", text=r.text[:3000], lang="", intended=None, src="written") for r in d.itertuples()]


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    E = os.environ.get; M, out, sh = E("MODEL"), E("OUT"), int(E("SHARD")); compat = f"{M}/tokenizer-compat"; R = rows(E("IN"), sh, int(E("NSHARD")), int(E("TEXTS", 70000))); done = []; print(len(R), "texts,", len({r["sid"] for r in R}), "sets,", sum(len(r["labels"]) for r in R), "questions", flush=True)
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=1024, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=1, logprobs=12)
    for c in range(0, len(R), 10000):
        B = R[c : c + 10000]; P = [[.5] * len(r["labels"]) for r in B]; ids = [(i, j, tok.apply_chat_template([{"role": "user", "content": P_YES.format(text=r["text"], kind=r["kind"].split(" (")[0], label=l, means=f" ({m})" if m else "")}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False)) for i, r in enumerate(B) for j, (l, m) in enumerate(zip(r["labels"], r["means"]))]
        for (i, j, _), o in zip(ids, llm.generate([{"prompt_token_ids": x} for _, _, x in ids], sp, use_tqdm=False)):
            y = n = 1e-6
            for v in o.outputs[0].logprobs[0].values():
                a = v.decoded_token.strip().lower(); y += math.exp(v.logprob) * (a == "yes"); n += math.exp(v.logprob) * (a == "no")
            P[i][j] = round(y / (y + n), 4)
        done += [dict(r, probs=p) for r, p in zip(B, P)]; pd.DataFrame(done).to_parquet(f"{out}/multi_sets{sh}.parquet"); k = [sum(x >= .5 for x in p) for p in P]
        print(f"{c + len(B)} of {len(R)} texts; labels per text {np.mean(k):.2f}, none {np.mean([x == 0 for x in k]):.3f}", flush=True)
    from common import hard_exit
    hard_exit()
