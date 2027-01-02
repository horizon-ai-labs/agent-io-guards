"""Data for classification where several labels can apply: label sets used as tags, texts written for 0 to 6 of their labels, screened texts we already have, and for every label a probability from Qwen4 that it applies.
MODEL=dir IN=broad_in.parquet OUT=dir SHARD=i NSHARD=n [SETS=2500 CALLS=3 PER=8 POOL=40000] python zeroshot/gen_multi.py      (one GPU, vLLM venv; IN = output of gen_broad.py prep, rows "web" and "short")
1. Spec: for a random passage (only a hint for the field), or for texts of any kind, the LLM designs a tag set of a drawn kind, size, naming style and language. Sets close to a test set are not used (rule of build_sets.py).
2. Write: CALLS x PER texts per set, each for a drawn group of labels, sometimes none.
3. Pool: each "web" / "short" text gets one of the sets made for texts of any kind.
4. Score: one yes/no question per text and label; probs = P(yes) / (P(yes) + P(no)), so they do not sum to 1.
OUT/multi_{SHARD}.parquet: sid, kind, style, label_lang, template, labels, means, text, lang, intended (label indices; null for pool texts), probs, src"""
import hashlib, json, math, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
import numpy as np, pandas as pd
from gen_broad import USE, overlaps, tests
from gen_sets import LANGS, STYLES, VOICE, clean, cut, draw, jparse
# kind, weight, sizes, usable for texts of any kind
KINDS = [("the topics the text touches on", 18, (5, 20), 1), ("the aspects of a product, place or service that the text comments on", 12, (4, 16), 0), ("the emotions or moods that can be felt in the text", 10, (4, 16), 1), ("everything the writer asks for or wants done", 9, (4, 16), 0),
         ("the problems or complaints the text mentions", 9, (4, 16), 0), ("the industries or fields of work the text concerns", 6, (5, 18), 1), ("the groups of people who are affected or addressed", 5, (4, 12), 1), ("the kinds of information the text contains (for example dates, prices, instructions)", 7, (4, 14), 1),
         ("properties of the writing (tone, style, form)", 6, (4, 12), 1), ("things a moderator or reviewer has to check in the text", 5, (4, 12), 0), ("the causes, effects or risks the text names", 5, (4, 14), 0), ("the skills, tools or knowledge the text refers to", 4, (4, 16), 0), ("the values, arguments or reasons the writer appeals to", 4, (4, 12), 1)]
P_SPEC = """Design one set of tags for texts. Any number of tags can apply to the same text: none, one or several. {where}
- The tags say: {kind}.
- Exactly {n} tags, all different, none a catch-all such as "other" or "none". Each can be judged on its own by reading the text, and it must be common for two or more to apply together.
- Tag style: {style}. Language of the tags: {lang}.
Return only JSON: {{"texts": "what the texts are, in a few English words", "labels": [{{"label": "...", "means": "short English explanation of when it applies"}}], "template": "a short {lang} sentence about the text with {{}} where one tag goes"}}"""
P_WRITE = """Write {k} different, realistic texts in {lang}. The texts are: {texts}. They will be tagged with this set; any number of tags can apply to one text:
{labels}

{ask}

Rules: exactly the given tags must apply to text i, and no other tag of the set. Express them through the content, as real people do; do not simply repeat the tag names. Write every text entirely in correct {lang}. Vary situations, names and wording. Length: {length}. Style: {voice}.
Return only JSON: {{"1": "text 1", ..., "{k}": "text {k}"}}"""
P_YES = """Text:
<<<
{text}
>>>

This text is being tagged. The tags say: {kind}. Each tag is judged on its own; several or none can apply.
Tag: {label}{means}
Does this tag apply to the text? Answer yes or no."""
LEN = ["one sentence each", "one or two sentences each", "two to four sentences each", "a paragraph of four to seven sentences each", "mixed lengths, from a few words to a paragraph"]


def spec(rng, doc):
    gen = rng.random() < .4; k = draw(rng, [(x, x[1]) for x in KINDS if x[3] or not gen]); lang = "English" if rng.random() < .6 else rng.choice(list(LANGS.values())); n = rng.randint(*k[2]); style = draw(rng, STYLES)
    where = f"They are for texts of any kind (a news article, a web page, a message, a review, a question ...) and will be used by {rng.choice(USE)}." if gen else f"This excerpt from a random web page is only a loose hint for the field in which they are used; do not write about the excerpt itself.\n<<<\n{cut(doc.strip(), 700)}\n>>>"
    return dict(kind=k[0], style=style, label_lang=lang, gen=gen), P_SPEC.format(where=where, kind=k[0], n=n, style=style, lang=lang)


def read_spec(s, o):
    j = jparse(o); L = j.get("labels") if isinstance(j, dict) else None; seen, lab, mean = set(), [], []
    for x in L if isinstance(L, list) else []:
        if isinstance(x, dict) and isinstance(x.get("label"), str) and 0 < len(x["label"].strip()) <= 120 and x["label"].strip().lower() not in seen: lab.append(x["label"].strip()); mean.append(str(x.get("means") or "")[:200]); seen.add(lab[-1].lower())
    if len(lab) < 3 or not clean(" ".join(lab), s["label_lang"]): return None
    t = j.get("template"); t = t if isinstance(t, str) and t.count("{}") == 1 and len(t) < 150 else ""
    return dict(s, labels=lab[:25], means=mean[:25], template=t, texts="texts of any kind: messages, reviews, posts, articles, questions" if s["gen"] else str(j.get("texts") or "short texts")[:200])


def write(rng, s, c, per):
    n = len(s["labels"]); G = [sorted(rng.sample(range(n), min(n, draw(rng, [(0, 10), (1, 27), (2, 28), (3, 20), (4, 10), (6, 5)])))) for _ in range(per)]
    lang = ("English" if c == 0 else rng.choice(list(LANGS.values()))) if s["label_lang"] == "English" else (s["label_lang"] if c != 1 else rng.choice(["English", *LANGS.values()]))
    ask = "\n".join(f"Text {i + 1}: " + ("; ".join(f'"{s["labels"][x]}"' for x in g) if g else "none of the tags (but the same kind of text)") for i, g in enumerate(G))
    return lang, G, P_WRITE.format(k=per, lang=lang, texts=s["texts"], labels="\n".join(f"- {a}: {b}" for a, b in zip(s["labels"], s["means"])), ask=ask, length=rng.choice(LEN), voice=rng.choice(VOICE))


def read_texts(o, G, lang):
    j = jparse(o); return [(j[str(i + 1)].strip(), g) for i, g in enumerate(G) if isinstance(j.get(str(i + 1)), str) and len(j[str(i + 1)].strip()) >= 3 and clean(j[str(i + 1)], lang)] if isinstance(j, dict) else []


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    from vllm_pii import ask
    E = os.environ.get; M, out, SH, NS, N, CALLS, PER, POOL = E("MODEL"), E("OUT"), int(E("SHARD")), int(E("NSHARD")), int(E("SETS", 2500)), int(E("CALLS", 3)), int(E("PER", 8)), int(E("POOL", 40000)); compat = f"{M}/tokenizer-compat"; rng = random.Random(f"multi {SH}")
    D = pd.read_parquet(E("IN")); D = D[D.src != "own"].drop_duplicates("text"); D = D.sample(frac=1, random_state=13).iloc[SH::NS]; docs = D[D.src == "web"].text.tolist(); D = D.iloc[:POOL]
    T = tests(",".join(f"{H}/{x}" for x in ("evals", "evals2", "evals_fresh", "evals_fresh2", "evals_multi")))
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=1024, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=1, logprobs=12)
    Q = [spec(rng, docs[i % len(docs)]) for i in range(N)]; O, _ = ask(llm, [p for _, p in Q], "0", temp=.9, max_out=4000); S = [s for s in (read_spec(s, o[0]) for (s, _), o in zip(Q, O)) if s]; n = len(S); S = [s for s in S if not overlaps(s["labels"], T)]; print(N, "asked,", n, "valid,", len(S), "without overlap", flush=True)
    for i, s in enumerate(S): s["sid"] = f"m{SH}-{i}"
    json.dump(S, open(f"{out}/multi_sets_{SH}.json", "w"), ensure_ascii=False, indent=1); G = [s for s in S if s["gen"]]; done = []
    Q = [(s, *write(rng, s, c, PER)) for s in S for c in range(CALLS)]; O, _ = ask(llm, [q[3] for q in Q], "0", temp=.8, max_out=6000); seen = set(); rows = []
    for (s, lang, g, _), o in zip(Q, O):
        for t, x in read_texts(o[0], g, lang):
            if (s["sid"], t) not in seen: seen.add((s["sid"], t)); rows.append(dict({k: v for k, v in s.items() if k not in ("gen", "texts")}, text=t, lang=lang, intended=x, src="written"))
    print(len(rows), "texts written for", len(S), "sets", flush=True); rows += [dict({k: v for k, v in rng.choice(G).items() if k not in ("gen", "texts")}, text=r.text[:3000], lang=r.lang, intended=None, src=r.src) for r in D.itertuples()]; rng.shuffle(rows)
    for c in range(0, len(rows), 10000):
        B = rows[c : c + 10000]; ids = [(i, j, tok.apply_chat_template([{"role": "user", "content": P_YES.format(text=r["text"], kind=r["kind"].split(" (")[0], label=l, means=f" ({m})" if m else "")}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False)) for i, r in enumerate(B) for j, (l, m) in enumerate(zip(r["labels"], r["means"]))]; P = [[.5] * len(r["labels"]) for r in B]
        for (i, j, _), o in zip(ids, llm.generate([{"prompt_token_ids": x} for _, _, x in ids], sp, use_tqdm=False)):
            y = n = 1e-6
            for v in o.outputs[0].logprobs[0].values():
                a = v.decoded_token.strip().lower(); y += math.exp(v.logprob) * (a == "yes"); n += math.exp(v.logprob) * (a == "no")
            P[i][j] = round(y / (y + n), 4)
        done += [dict(r, probs=p) for r, p in zip(B, P)]; pd.DataFrame(done).to_parquet(f"{out}/multi_{SH}.parquet"); w = [(r, p) for r, p in zip(B, P) if r["src"] == "written"]; a = np.concatenate([np.array(p)[r["intended"]] for r, p in w]); b = np.concatenate([np.delete(p, r["intended"]) for r, p in w])
        print(f"{c + len(B)} of {len(rows)} texts; yes >= .5: intended {np.mean(a >= .5):.3f}, other labels {np.mean(b >= .5):.3f}; labels per pool text {np.mean([sum(x >= .5 for x in p) for r, p in zip(B, P) if r['src'] != 'written']):.2f}", flush=True)
    from common import hard_exit
    hard_exit()
