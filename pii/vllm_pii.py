"""PII teacher and document writer on our own GPU (vLLM venv, Qwen4-35B-A3B): same rules, alignment and scores as pii/or_pii.py, same prompts as pii/gen_docs.py.
Eval:  MODEL=dir DEV=dir N=100 OUT=file.json MODES="0:1,low:1,high:1,high:3" python pii/vllm_pii.py eval      (reasoning effort, 0 = off : samples per text)
Label: MODEL=dir IN=docs.jsonl OUT=file.jsonl MODE=low:1 [SHARD=i NSHARD=n] python pii/vllm_pii.py label     -> {id, ents: [...], (several samples: ents of a majority)}
Write: MODEL=dir N=requests SEED=1 OUT=file.jsonl python pii/vllm_pii.py write                              -> documents as gen_docs.py"""
import collections, glob, json, os, random, re, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "sentiment")]
from or_pii import RULES, align_pii, chunks, parse_json, redaction
import gen_docs


def ask(llm, prompts, effort, k=1, temp=None, max_out=2500, max_think=5000):
    from vllm import SamplingParams
    on = effort != "0"; tok = llm.get_tokenizer(); kw = {"reasoning_effort": effort} if on else {}
    sp = SamplingParams(temperature=(0 if k == 1 else .7) if temp is None else temp, top_p=.95, n=k, max_tokens=max_out + (max_think if on else 0), seed=0, skip_special_tokens=False)
    # template applied here, not by llm.chat(): vLLM's qwen4 renderer refuses it
    ids = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=on, **kw) for p in prompts]
    o = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False); end = re.compile(r"<\|im_end\|>|<\|endoftext\|>")
    return [[end.sub("", c.text.split("</think>")[-1]) if "</think>" in c.text or not on else None for c in x.outputs] for x in o], sum(len(c.token_ids) for x in o for c in x.outputs)


def label(llm, texts, mode):
    """-> per text the entities {text, type} given by more than half of the valid samples (None when no sample is valid), tokens"""
    e, k = mode.split(":"); R, n = ask(llm, [RULES.format(n=1, texts=f"[1]\n<<<\n{t}\n>>>") for t in texts], e, int(k)); out = []
    for s in R:
        J = [j["1"] for j in (parse_json(x or "") for x in s) if isinstance(j, dict) and isinstance(j.get("1"), list)]
        c = collections.Counter(p for j in J for p in {(x["text"], x["type"]) for x in j if isinstance(x, dict) and isinstance(x.get("text"), str) and isinstance(x.get("type"), str)})
        out.append([dict(text=a, type=b) for (a, b), m in c.items() if 2 * m > len(J)] if J else None)
    return out, n


if __name__ == "__main__":
    from vllm import LLM
    from common import hard_exit
    compat = f"{os.environ['MODEL']}/tokenizer-compat"; out = os.environ["OUT"]
    llm = LLM(os.environ["MODEL"], tokenizer=compat if os.path.isdir(compat) else None, max_model_len=12288, gpu_memory_utilization=0.92, max_num_seqs=512, limit_mm_per_prompt={"image": 0, "video": 0})
    if sys.argv[1] == "eval":
        N, B, items, res = int(os.environ.get("N", 100)), {}, [], {}
        for p in sorted(glob.glob(f"{os.environ['DEV']}/*.jsonl")):   # the same documents as or_pii.py eval
            b = os.path.basename(p)[:-6]; R = [json.loads(l) for l in open(p)]; random.Random(0).shuffle(R); B[b] = R[:N]; items += [((b, i, o), c) for i, r in enumerate(B[b]) for o, c in chunks(r["text"])]
        for m in os.environ["MODES"].split(","):
            t0 = time.time(); E, n = label(llm, [c for _, c in items], m); P = {b: [[] for _ in R] for b, R in B.items()}
            for ((b, i, o), c), e in zip(items, E):
                P[b][i] += [[x + o, y + o, t] for x, y, t in align_pii(c, e or [])]
            s = {b: redaction(B[b], P[b]) for b in B}; res[f"qwen4@{m}"] = dict(scores=s, preds=P)
            print("RESULT", m, s, "mean f1", round(sum(x["f1"] for x in s.values()) / len(B), 3), "invalid", sum(e is None for e in E), "/", len(E), f"{len(items) / (time.time() - t0):.1f} texts/s {n / (time.time() - t0):.0f} tok/s", flush=True)
            json.dump(res, open(out, "w"), ensure_ascii=False)
    elif sys.argv[1] == "label":
        done = {json.loads(l)["id"] for l in open(out) if l.endswith("}\n")} if os.path.exists(out) else set()
        R = [r for r in map(json.loads, open(os.environ["IN"])) if r["id"] not in done][int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]
        with open(out, "a") as f:
            for c in range(0, len(R), 4000):
                t0 = time.time(); E, n = label(llm, [r["text"][:4000] for r in R[c:c + 4000]], os.environ["MODE"])
                f.writelines(json.dumps(dict(id=r["id"], ents=e), ensure_ascii=False) + "\n" for r, e in zip(R[c:c + 4000], E) if e is not None)
                f.flush(); print("labelled", c + len(E), "/", len(R), f"{n / (time.time() - t0):.0f} tok/s", flush=True)
    else:
        seed, N, S = int(os.environ.get("SEED", 1)), int(os.environ["N"]), collections.Counter()
        with open(out, "a") as f:
            for c in range(0, N, 2000):
                Q = [(q, random.Random(f"qwen4 {seed} {q}")) for q in range(c, min(N, c + 2000))]; X = [gen_docs.specs(r) for _, r in Q]
                O, _ = ask(llm, [x[2] for x in X], "0", temp=1.0, max_out=6000)
                for (q, rng), (lang, A, _), o in zip(Q, X, O):
                    for r in gen_docs.parse(o[0] or "", A, lang, rng, f"qwen4gpu-{seed}-{q}", S):
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush(); print("written", dict(S), flush=True)
    hard_exit(0)
