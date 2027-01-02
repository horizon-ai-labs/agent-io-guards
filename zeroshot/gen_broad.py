"""Data round 2 for the single-pass classifier: soft labels from Qwen4 over broad label sets, for screened texts we already have.
python zeroshot/gen_broad.py prep OLD.parquet SETS.parquet OUT.parquet EVALDIR[,more]      (no GPU)
MODEL=dir IN=prep.parquet OUT=dir SHARD=i NSHARD=n [SETS=1000] python zeroshot/gen_broad.py      (one GPU, vLLM venv)
prep writes the texts: "own" = text with the label set it was written for (multilingual-zeroshot-synthetic); "web" = web passage, "short" = short text, both for broad label sets. Label sets that share >= 3 names and >= 30% of their labels
with a test set of 10 or more labels (rule of build_sets.py) are not used; their texts go to "web" / "short".
The job designs SETS broad label sets per shard (topics, sections, genres, moods, ...), draws one for each "web" / "short" text and scores every text over its whole set (letter probabilities, two label orders, as in gen_sets.py).
LANGSET=v2: for the texts of fetch_languages.py; half of the non-English label sets are in the added languages (languages_v2.py), set names start with "c" and other sets are drawn than in round 2.
OUT/broad_{SHARD}.parquet: sid, kind, style, label_lang, template, labels, means, text, lang, probs, src"""
import glob, hashlib, json, math, os, random, re, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
import numpy as np, pandas as pd
import gen_sets
from gen_sets import LANGS, LET, STYLES, clean, draw, jparse
from languages_v2 import LABELS, SCRIPTS
V2 = os.environ.get("LANGSET") == "v2"; gen_sets.SCR.update(SCRIPTS if V2 else {})
norm = lambda s: " ".join(sorted(re.sub(r"[\W_]+", " ", s.lower()).split()))
# kind, weight, (sizes), what it can be asked about
KINDS = [("the main topic of the text, in broad everyday categories that together cover nearly everything people write about", 26, (4, 25), "web short"), ("the section of a newspaper, news site or magazine the text belongs to", 9, (4, 16), "web"),
         ("the field of knowledge or school subject the text is about", 7, (5, 25), "web"), ("the type or genre of the text", 9, (4, 20), "web"), ("the purpose of the text, what it wants to achieve", 5, (3, 10), "web short"), ("who the text is written for", 4, (3, 9), "web"),
         ("the tone or style of the writing", 5, (3, 9), "web short"), ("the emotion or mood the writer expresses", 14, (3, 20), "short"), ("the sentiment of the text, from bad to good", 9, (2, 7), "web short"),
         ("the area of life a question or message from the public is about", 9, (5, 25), "short"), ("the kind of answer or reaction the writer expects", 3, (3, 10), "short")]
USE = ["a public library", "a radio station", "a market research agency", "a blog platform", "a museum", "a podcast directory", "a school", "a city council", "a social network", "a search engine", "a web archive", "a publisher", "a questions-and-answers site", "a television channel", "a university course",
       "an app for diaries", "a translation agency", "a browser extension", "a newsletter service", "a charity", "a research project on language", "a forum", "a news aggregator", "a call centre", "an online encyclopedia", "a survey institute", "a magazine", "a children's website", "a radio call-in show", "a data science team"]
P_SPEC = """Design one label set for classifying texts of any kind (a news article, a web page, a message, a review, a question ...). It will be used by {use}.
- The labels say: {kind}.
- Exactly {n} labels, all different, none a catch-all such as "other". Nearly every ordinary text should fit one of them, and a careful person must be able to tell them apart.
- Do not copy a well-known list; choose your own cut, but in plain, common words.
- Label style: {style}. Language of the labels: {lang}.
Return only JSON: {{"labels": [{{"label": "...", "means": "short English explanation"}}], "template": "a short {lang} sentence about the text with {{}} where the label goes"}}"""
P_SCORE = """Classify a text with this label set. The labels say: {kind}.
{opts}

Text:
<<<
{text}
>>>

Which label fits best? Answer with its letter only."""


def tests(dirs):
    T = {}
    for d in dirs.split(","):
        for p in glob.glob(f"{d}/*.json"):
            j = json.load(open(p))
            if len(j.get("labels", [])) >= 10: T[os.path.basename(p)[:-5]] = {norm(x) for x in j["labels"]}
    return T


def overlaps(labels, T): N = {norm(x) for x in labels}; return [k for k, t in T.items() if len(N & t) >= 3 and len(N & t) >= .3 * len(N)]


def prep(old, sets, out, ev):
    T = tests(ev); D = pd.read_parquet(old); hit = {k: bool(overlaps(k, T)) for k in {tuple(x) for x in D.candidate_labels}}; D["hit"] = [hit[tuple(x)] for x in D.candidate_labels]; rng = random.Random(5); R = []
    for r in D.itertuples():
        t = r.text[:3000]; web = "passage" in r.kind
        if not r.hit:
            L, g = list(r.candidate_labels), set(r.gold_labels)
            if r.kind.startswith("tax") and rng.random() < .6:   # few sets with many texts: mostly random parts of them, with the gold label
                n = rng.randint(min(3, len(L)), len(L)); o = rng.sample([x for x in L if x not in g], max(0, n - len(g))); L = [x for x in L if x in g or x in o]
            sid = "own-" + hashlib.md5("|".join(L).encode()).hexdigest()[:12]; R.append(("own", sid if not r.kind.startswith("tax") else f"{sid}-{rng.randrange(40)}", r.task, r.hypothesis_template or "", L, t, r.lang))
        if web: R += [("web", "", "", "", [], t, r.lang)] * 3
        elif r.hit: R.append(("short", "", "", "", [], t, r.lang))
    S = pd.read_parquet(sets, columns=["text", "text_language"]).sample(110000, random_state=5); R += [("short", "", "", "", [], t[:3000], l) for t, l in zip(S.text, S.text_language)]
    R += [("short", "", "", "", [], r.text[:3000], r.lang) for r in D[(D.kind.str.contains("short")) & ~D.hit].sample(50000, random_state=6).itertuples()]
    d = pd.DataFrame(R, columns=["src", "sid", "kind", "template", "labels", "text", "lang"]).sample(frac=1, random_state=7).reset_index(drop=True); d.to_parquet(out); print(d.src.value_counts().to_dict(), d[d.src == "own"].sid.nunique(), "own sets")


def spec(rng):
    k = draw(rng, [(k, k[1]) for k in KINDS]); lang = "English" if rng.random() < .6 else rng.choice(LABELS if V2 and rng.random() < .5 else list(LANGS.values())); n = rng.randint(*k[2]); style = draw(rng, STYLES)
    return dict(kind=k[0], use=k[3], style=style, label_lang=lang), P_SPEC.format(use=rng.choice(USE), kind=k[0], n=n, style=style, lang=lang)


def read_spec(s, o):
    j = jparse(o); L = j.get("labels") if isinstance(j, dict) else None; seen, lab, mean = set(), [], []
    for x in L if isinstance(L, list) else []:
        if isinstance(x, dict) and isinstance(x.get("label"), str) and 0 < len(x["label"].strip()) <= 120 and x["label"].strip().lower() not in seen: lab.append(x["label"].strip()); mean.append(str(x.get("means") or "")[:200]); seen.add(lab[-1].lower())
    t = j.get("template") if isinstance(j, dict) else None; t = t if isinstance(t, str) and t.count("{}") == 1 and len(t) < 150 else ""
    return dict(s, labels=lab[:50], means=mean[:50], template=t) if len(lab) >= 2 and clean(" ".join(lab) + t, s["label_lang"]) else None


if __name__ == "__main__" and sys.argv[1:2] == ["prep"]: prep(*sys.argv[2:6])
elif __name__ == "__main__":
    from vllm import LLM, SamplingParams
    from vllm_pii import ask
    M, out, SH, NS, N = os.environ["MODEL"], os.environ["OUT"], int(os.environ["SHARD"]), int(os.environ["NSHARD"]), int(os.environ.get("SETS", 1000)); compat = f"{M}/tokenizer-compat"; rng = random.Random(f"broad {'v2 ' if V2 else ''}{SH}")
    D = pd.read_parquet(os.environ["IN"]); D = D[[int(hashlib.md5((s or str(i)).encode()).hexdigest(), 16) % NS == SH for i, s in zip(D.index, D.sid)]].reset_index(drop=True); T = tests(",".join(f"{H}/{x}" for x in ("evals", "evals2", "evals_fresh", "evals_fresh2", "evals_fresh3")))
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    Q = [spec(rng) for _ in range(N)]; O, _ = ask(llm, [p for _, p in Q], "0", temp=.8, max_out=4000); S = [s for s in (read_spec(s, o[0]) for (s, _), o in zip(Q, O)) if s]; n = len(S); S = [s for s in S if not overlaps(s["labels"], T)]; print(N, "asked,", n, "valid,", len(S), "without overlap", flush=True)
    for i, s in enumerate(S): s["sid"] = f"{'c' if V2 else 'b'}{SH}-{i}"
    json.dump(S, open(f"{out}/broad_sets_{SH}.json", "w"), ensure_ascii=False, indent=1); by = {u: [s for s in S if u in s["use"].split()] for u in ("web", "short")}; rows = []
    for r in D.itertuples(): s = dict(sid=r.sid, kind=r.kind, style="", label_lang="English", template=r.template, labels=list(r.labels), means=[]) if r.src == "own" else {k: v for k, v in rng.choice(by[r.src]).items() if k != "use"}; rows.append(dict(s, text=r.text, lang=r.lang, src=r.src))
    rows.sort(key=lambda r: r["sid"]); print(len(rows), "texts", flush=True); done = []
    for c in range(0, len(rows), 40000):
        B = rows[c : c + 40000]; P = [np.zeros(len(r["labels"])) for r in B]
        for k in range(2):
            od = [random.Random(f"{r['sid']} {k}").sample(range(len(r["labels"])), len(r["labels"])) for r in B]
            ids = [tok.apply_chat_template([{"role": "user", "content": P_SCORE.format(kind=r["kind"], opts="\n".join(f"{LET[i]}. {r['labels'][x]}" + (f" ({r['means'][x]})" if r["means"] else "") for i, x in enumerate(o)), text=r["text"])}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for r, o in zip(B, od)]
            for p, o, g in zip(P, od, llm.generate([{"prompt_token_ids": x[:8000]} for x in ids], sp, use_tqdm=False)):
                q = np.full(len(o), 1e-5)
                for v in g.outputs[0].logprobs[0].values():
                    a = v.decoded_token.strip(); i = LET.find(a) if len(a) == 1 else -1
                    if 0 <= i < len(q): q[o[i]] += math.exp(v.logprob)
                p += q / q.sum() / 2
        done += [dict(r, probs=p.round(5).tolist()) for r, p in zip(B, P)]; pd.DataFrame(done).to_parquet(f"{out}/broad_{SH}.parquet"); print(c + len(B), "scored; best label >= .5:", round(float(np.mean([p.max() >= .5 for p in P])), 3), flush=True)
    from common import hard_exit
    hard_exit()
