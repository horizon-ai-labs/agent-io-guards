"""Self-hosted NER teachers with thinking and self-consistency voting (vLLM venv). Same prompts as ner/teacher_ner.py; alignment with ner/align2.py.
Eval:  python ner/teacher_vote.py eval OUT.json ner/uner/dev N_PER_SET   MODEL=... [PROMPT_V=1|2] [K=5] [THINKS=0,1] [EFFORT=low, Qwen4]
       -> for thinking off and on: F1 of single samples (mean) and of the vote (spans in at least TH of K samples), first 150 and all N per set
Label: IN=passages.parquet SHARD=i NSHARD=n OUT=file.jsonl K=5 THINK=0|1 python ner/teacher_vote.py label
       -> {pid, text, lang, k, votes: [[start, end, type, count], ...]} (all spans of all valid samples; k = valid samples)"""
import collections, json, os, sys, time
os.environ.setdefault("OPENROUTER_API_KEY", "unused"); os.environ.setdefault("OPENROUTER_BASE_URL", "unused")
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "sentiment")]
from align2 import align2
from teacher_ner import PROMPT, parse_json


RAW = []   # entity strings of the last sample() call, before alignment


def sample(llm, texts, think, k, max_think=int(os.environ.get("MAX_THINK", 3000))):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0 if k == 1 else 0.7, top_p=0.95, n=k, max_tokens=800 + (max_think if think else 0), seed=0, skip_special_tokens=False)
    tok = llm.get_tokenizer(); kw = {"reasoning_effort": os.environ["EFFORT"]} if think and os.environ.get("EFFORT") else {}
    # template applied here, not by llm.chat(): vLLM's qwen4 renderer refuses it
    ids = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=t[:3000])}], tokenize=True, add_generation_prompt=True, return_dict=False,
                                   enable_thinking=bool(think), **kw) for t in texts]
    outs = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
    R, ntok = [], 0; RAW.clear()
    for t, o in zip(texts, outs):
        s = []; RAW.append([])
        for c in o.outputs:
            ntok += len(c.token_ids); body = c.text.split("</think>")[-1] if "</think>" in c.text else ("" if think else c.text)
            j = parse_json(body); RAW[-1].append(j.get("entities") if isinstance(j, dict) else None); s.append(align2(t, j["entities"]) if isinstance(j, dict) and isinstance(j.get("entities"), list) else None)
        R.append(s)
    return R, ntok


def count(samples):
    ok = [s for s in samples if s is not None]; return len(ok), collections.Counter(tuple(e) for s in ok for e in s)


def vote_from_counts(votes, k, share=.5):
    """Non-overlapping spans found in more than `share` of the k valid samples, most frequent first."""
    out = []
    for a, b, t, n in sorted(votes, key=lambda x: (-x[3], x[0] - x[1])):
        if n > share * k and not any(a < y and b > x for x, y, _ in out):
            out.append([a, b, t])
    return sorted(out)


def vote(samples, share=.5):
    k, c = count(samples); return vote_from_counts([[*e, n] for e, n in c.items()], k, share)


if __name__ == "__main__":
    import numpy as np, pandas as pd
    from vllm import LLM
    from common import hard_exit
    mode, K = sys.argv[1], int(os.environ.get("K", 5))
    compat = f"{os.environ['MODEL']}/tokenizer-compat"   # Qwen4: the plain Hugging Face tokenizer files
    llm = LLM(os.environ["MODEL"], tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, limit_mm_per_prompt={"image": 0, "video": 0})
    if mode == "eval":
        from or_teacher import f1s, load
        out, ev, n = sys.argv[2], sys.argv[3], int(sys.argv[4]); R = load(ev, n); seen = collections.Counter(); first = []
        for r in R:
            first.append(seen[r[0]] < 150); seen[r[0]] += 1
        mean = lambda P, m=None: float(np.mean(list((f1s(R, P) if m is None else f1s([r for r, x in zip(R, m) if x], [p for p, x in zip(P, m) if x])).values())))
        res = {}
        for think in map(int, os.environ.get("THINKS", "0,1").split(",")):
            t0 = time.time(); S, ntok = sample(llm, [r[1] for r in R], think, K); dt = time.time() - t0
            single = [mean([s[i] for s in S]) for i in range(K)]; V = [vote(s) for s in S]
            res[f"think{think}"] = r = dict(single=single, vote=mean(V), vote150=mean(V, first), single150=mean([s[0] for s in S], first),
                                            vote_by_share={x: mean([vote(s, x) for s in S]) for x in (.2, .3, .5, .7)}, fail=float(np.mean([x is None for s in S for x in s])),
                                            tokens=ntok, seconds=dt, per_set=f1s(R, V), samples=S, raw=list(RAW))
            print(os.environ["MODEL"], "think", think, {a: b for a, b in r.items() if a not in ("samples", "raw")}, flush=True); json.dump(res, open(out, "w"))
    else:
        think = int(os.environ.get("THINK", 0)); df = pd.read_parquet(os.environ["IN"]); df = df.iloc[int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]
        done = {json.loads(l)["pid"] for l in open(os.environ["OUT"])} if os.path.exists(os.environ["OUT"]) else set(); df = df[~df.pid.isin(done)]
        with open(os.environ["OUT"], "a") as f:
            for c in range(0, len(df), 4000):
                part = df.iloc[c:c + 4000]; t0 = time.time(); S, ntok = sample(llm, part.text.tolist(), think, K)
                for (pid, text, lang), s in zip(part[["pid", "text", "lang"]].values, S):
                    k, cn = count(s)
                    if k:
                        f.write(json.dumps(dict(pid=int(pid), text=text, lang=lang, k=k, votes=sorted([*e, n] for e, n in cn.items())), ensure_ascii=False) + "\n")
                f.flush(); print("labelled", c + len(part), "/", len(df), f"{ntok / (time.time() - t0):.0f} tok/s", flush=True)
        print("done", flush=True)
    hard_exit(0)
