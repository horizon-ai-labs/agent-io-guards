"""How good is the teacher itself? Accuracy of the teacher of gen_broad.py (same prompt, two label orders) on development sets in the format of build_evals.py.
MODEL=dir OUT=dir EVALS=file.json,... [PER=500] python zeroshot/teacher_eval.py      (one GPU, vLLM venv) -> OUT/teacher.json: accuracy per set and language"""
import json, math, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
import numpy as np
from gen_broad import LET, P_SCORE
if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    M, PER = os.environ["MODEL"], int(os.environ.get("PER", 500)); compat = f"{M}/tokenizer-compat"
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=.92, max_num_seqs=512, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20); R = {}
    for f in os.environ["EVALS"].split(","):
        d = json.load(open(f)); L = d["labels"]; n = os.path.basename(f)[:-5]
        if len(L) > 50: continue
        I = random.Random(0).sample(d["items"], min(PER, len(d["items"]))) if len({i["lang"] for i in d["items"]}) == 1 else d["items"][:4000]; P = np.zeros((len(I), len(L)))
        for k in range(2):
            od = [random.Random(f"{i} {k}").sample(range(len(L)), len(L)) for i in range(len(I))]
            ids = [tok.apply_chat_template([{"role": "user", "content": P_SCORE.format(kind=d["template"].replace("{}", "<label>"), opts="\n".join(f"{LET[i]}. {L[x]}" for i, x in enumerate(o)), text=r["text"])}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for r, o in zip(I, od)]
            for j, (o, g) in enumerate(zip(od, llm.generate([{"prompt_token_ids": x[:8000]} for x in ids], sp, use_tqdm=False))):
                for v in g.outputs[0].logprobs[0].values():
                    a = v.decoded_token.strip(); i = LET.find(a) if len(a) == 1 else -1
                    if 0 <= i < len(L): P[j, o[i]] += math.exp(v.logprob)
        ok = P.argmax(1) == np.array([i["gold"] for i in I]); lang = np.array([i["lang"] for i in I]); R[n] = dict(acc=float(ok.mean()), by_lang={l: float(ok[lang == l].mean()) for l in sorted(set(lang))}); print(n, len(I), R[n], flush=True); json.dump(R, open(os.environ["OUT"] + "/teacher.json", "w"), indent=1)
    from common import hard_exit
    hard_exit()
