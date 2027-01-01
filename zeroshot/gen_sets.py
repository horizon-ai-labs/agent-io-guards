"""Zero-shot v2 data: many different label sets, short texts written for them, and soft labels over the WHOLE set.
MODEL=dir DOCS=docs.parquet OUT=dir N=sets SHARD=i [PER=12 CALLS=3] python zeroshot/gen_sets.py      (one GPU, vLLM venv)
1. Spec: for a random FineWeb / FineWeb-2 excerpt (only a hint for the field) the LLM designs a label set of a drawn kind, size, naming style and language, with a short meaning per label.
2. Write: for each set CALLS x PER texts, each written for one drawn label, in English, the label language or another language. Sets about documents also get the excerpt itself as a text.
3. Score: the LLM sees the text and all options (letters, with meanings, two fixed orders per set) and its letter probabilities, averaged over both orders, are the soft labels.
OUT/rows_{SHARD}.parquet: sid, kind, style, label_lang, template, labels, means, text, lang, intended (-1 for excerpts), probs"""
import json, math, os, random, string, sys, unicodedata
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
LANGS = dict(eng_Latn="English", deu_Latn="German", fra_Latn="French", spa_Latn="Spanish", por_Latn="Portuguese", ita_Latn="Italian", nld_Latn="Dutch", pol_Latn="Polish", rus_Cyrl="Russian", ukr_Cyrl="Ukrainian", tur_Latn="Turkish",
             arb_Arab="Arabic", hin_Deva="Hindi", cmn_Hani="Chinese", jpn_Jpan="Japanese", kor_Hang="Korean", vie_Latn="Vietnamese", ind_Latn="Indonesian", tha_Thai="Thai", ces_Latn="Czech", slk_Latn="Slovak", swe_Latn="Swedish",
             dan_Latn="Danish", nob_Latn="Norwegian", fin_Latn="Finnish", ell_Grek="Greek", heb_Hebr="Hebrew", fas_Arab="Persian", ron_Latn="Romanian", hun_Latn="Hungarian", bul_Cyrl="Bulgarian", hrv_Latn="Croatian", srp_Cyrl="Serbian",
             slv_Latn="Slovenian", ekk_Latn="Estonian", lit_Latn="Lithuanian", cat_Latn="Catalan", ben_Beng="Bengali", urd_Arab="Urdu", tam_Taml="Tamil", tel_Telu="Telugu", mar_Deva="Marathi", zsm_Latn="Malay", fil_Latn="Filipino",
             swh_Latn="Swahili", yor_Latn="Yoruba")
# kind, weight, sizes (None = drawn from SIZES), whether the excerpt itself can be classified with it
KINDS = [("what the writer wants to get done (intents of a voice assistant, app or chat bot), fine-grained: some labels share the same object but differ in the action, others share the action but differ in the object", 24, None, 0),
         ("what a customer's or member's message is about (reasons for contact)", 12, None, 0), ("the department, team or queue that should handle the message", 6, (3, 15), 0),
         ("the topic of the text, all labels at the same level of detail", 12, None, 1), ("the emotion or feeling the writer expresses", 6, (4, 14), 0),
         ("the sentiment, rating or attitude of the text", 5, (2, 6), 0), ("how urgent, severe or important the matter is", 4, (2, 5), 0), ("the type or format of the text", 6, (4, 20), 1),
         ("the product, service or object category the text belongs to", 6, None, 1), ("the kind of problem, fault or cause that is described", 6, None, 0), ("the writer's position on one debated question in this field", 3, (2, 5), 0),
         ("a simple check with two or three outcomes, each outcome named by what it says about the text (not just yes and no)", 5, (2, 3), 0), ("the occupation, skill or field of study the text is about", 3, None, 1),
         ("who the text is written for or who wrote it", 3, (3, 10), 1)]
SIZES = [((3, 6), 30), ((7, 12), 30), ((13, 25), 25), ((26, 50), 15)]
STYLES = [("one or two plain words each", 30), ("short noun phrases", 20), ("short verb phrases", 10), ("snake_case names as in program code", 12), ("terse lower-case system names as developers write them", 8), ("Title Case names as in a menu", 8),
          ("short descriptions of 4 to 10 words", 12)]
LEN = ["a few words each", "one short sentence each", "one or two sentences each", "two to four sentences each", "mixed lengths, from three words to three sentences"]
VOICE = ["natural everyday language", "informal, as typed on a phone", "spoken language, as transcribed by a speech recogniser", "neutral written language", "mixed registers, from curt to chatty"]
P_SPEC = """You design label sets for text classification. This excerpt from a random web page is only a loose hint for the field in which the classifier is used; do not write about the excerpt itself.
<<<
{doc}
>>>

Design one realistic label set for short texts from this field (or a neighbouring one).
- The labels say: {kind}.
- Exactly {n} labels, all different, none a catch-all such as "other". A careful person must be able to tell them apart{close}.
- Label style: {style}. Language of the labels: {lang}.
Return only JSON: {{"texts": "what the texts are, in a few English words", "labels": [{{"label": "...", "means": "short English explanation"}}], "template": "a short {lang} sentence about the text with {{}} where the label goes"}}"""
P_WRITE = """Write {k} different, realistic texts in {lang}. The texts are: {texts}. Each one is written for one label of this label set:
{labels}

{ask}

Rules: for text i the given label must fit clearly better than every other label. Express it through the content, as real people do; do not simply repeat the label. Write every text entirely in correct {lang}. Vary situations, names and wording. Length: {length}. Style: {voice}.
Return only JSON: {{"1": "text 1", ..., "{k}": "text {k}"}}"""
P_SCORE = """Classify a text with this label set. The labels say: {kind}.
{opts}

Text:
<<<
{text}
>>>

Which label fits best? Answer with its letter only."""
LET = string.ascii_uppercase + string.ascii_lowercase


SCR = dict(Russian="CYRILLIC", Ukrainian="CYRILLIC", Bulgarian="CYRILLIC", Serbian="CYRILLIC", Arabic="ARABIC", Persian="ARABIC", Urdu="ARABIC", Hindi="DEVANAGARI", Marathi="DEVANAGARI", Chinese="CJK", Japanese="CJK HIRAGANA KATAKANA",
           Korean="HANGUL CJK", Thai="THAI", Greek="GREEK", Hebrew="HEBREW", Bengali="BENGALI", Tamil="TAMIL", Telugu="TELUGU")


def clean(t, lang):
    """Only letters of the language's own script or Latin (the writer sometimes slips into another language), and some of its own where it has one"""
    ok = SCR.get(lang, "").split(); S = {unicodedata.name(c, "X").split()[0].split("-")[0] for c in t if c.isalpha()} - {"LATIN", "FULLWIDTH", "MICRO", "FEMININE", "MASCULINE", "DOUBLE", "MODIFIER"}
    return S <= set(ok) and (not ok or bool(S) or len(t) < 15)


def draw(rng, W): return rng.choices([w[0] for w in W], [w[1] for w in W])[0]


def jparse(s):
    s = s or ""; a, b = s.find("{"), s.rfind("}")
    try: return json.loads(s[a : b + 1], strict=False)
    except Exception: return None


def cut(t, m):
    if len(t) <= m: return t
    i = t.rfind("\n", m // 2, m); return t[: i if i > 0 else m].strip()


def spec(rng, doc, code):
    k = rng.choices(KINDS, [x[1] for x in KINDS])[0]; lo, hi = k[2] or draw(rng, SIZES); n = rng.randint(lo, hi); en = code == "eng_Latn" or rng.random() < .6 or code not in LANGS
    s = dict(kind=k[0], self=k[3], n=n, style=draw(rng, STYLES), label_lang="English" if en else LANGS[code], doc=cut(doc.strip(), 1500), doc_lang=LANGS.get(code, code), texts="")
    return s, P_SPEC.format(doc=s["doc"][:700], kind=k[0], n=n, close=", but several should be close neighbours" if n > 6 and rng.random() < .6 else "", style=s["style"], lang=s["label_lang"])


def read_spec(s, o):
    j = jparse(o); L = j.get("labels") if isinstance(j, dict) else None
    if not isinstance(L, list): return None
    seen, lab, mean = set(), [], []
    for x in L:
        if isinstance(x, dict) and isinstance(x.get("label"), str) and 0 < len(x["label"].strip()) <= 120 and x["label"].strip().lower() not in seen:
            lab.append(x["label"].strip()); mean.append(str(x.get("means") or "")[:200]); seen.add(lab[-1].lower())
    t = j.get("template"); t = t if isinstance(t, str) and t.count("{}") == 1 and len(t) < 150 else ""
    return dict(s, labels=lab[:50], means=mean[:50], template=t, texts=str(j.get("texts") or "short messages")[:200]) if len(lab) >= 2 and clean(" ".join(lab) + t, s["label_lang"]) else None


def write(rng, s, c, per):
    n = len(s["labels"]); w = (rng.sample(range(n), n) * (per // n + 1))[:per]
    lang = ("English" if c == 0 else rng.choice(list(LANGS.values()))) if s["label_lang"] == "English" else (s["label_lang"] if c != 1 else rng.choice(["English", *LANGS.values()]))
    return lang, w, P_WRITE.format(k=per, lang=lang, texts=s["texts"], labels="\n".join(f"- {a}: {b}" for a, b in zip(s["labels"], s["means"])), ask="\n".join(f'Text {i + 1}: label "{s["labels"][x]}"' for i, x in enumerate(w)),
                                   length=rng.choice(LEN), voice=rng.choice(VOICE))


def read_texts(o, w, lang):
    j = jparse(o); return [(j[str(i + 1)].strip(), x) for i, x in enumerate(w) if isinstance(j.get(str(i + 1)), str) and len(j[str(i + 1)].strip()) >= 3 and clean(j[str(i + 1)], lang)] if isinstance(j, dict) else []


def score_prompt(s, order, text): return P_SCORE.format(kind=s["kind"].split(":")[0], opts="\n".join(f"{LET[i]}. {s['labels'][x]} ({s['means'][x]})" for i, x in enumerate(order)), text=text[:3000])


if __name__ == "__main__":
    import numpy as np, pandas as pd
    from vllm import LLM, SamplingParams
    from vllm_pii import ask
    M, out, N, SH, PER, CALLS = os.environ["MODEL"], os.environ["OUT"], int(os.environ["N"]), int(os.environ.get("SHARD", 0)), int(os.environ.get("PER", 12)), int(os.environ.get("CALLS", 3)); compat = f"{M}/tokenizer-compat"
    D = pd.read_parquet(os.environ["DOCS"], columns=["text", "lang"]); D = D[D.text.str.len() > 200]; en = D.lang == "eng_Latn"
    w = np.where(en, .25 / en.sum(), .75 / (~en).sum()); D = D.sample(N * (SH + 1), weights=w, random_state=11).iloc[N * SH :]   # the same draw order in every shard: no excerpt is used twice
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}); tok = llm.get_tokenizer(); rows = []
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for c in range(0, N, 1500):
        rng = random.Random(f"zs2 {SH} {c}"); S = [spec(rng, t, l) for t, l in zip(D.text.iloc[c : c + 1500], D.lang.iloc[c : c + 1500])]
        O, _ = ask(llm, [p for _, p in S], "0", temp=.9, max_out=4000); S = [s for s in (read_spec(s, o[0]) for (s, _), o in zip(S, O)) if s]
        Q = [(i, *write(rng, s, k, PER)) for i, s in enumerate(S) for k in range(CALLS)]; O, _ = ask(llm, [q[3] for q in Q], "0", temp=.8, max_out=4000)
        T = [(i, lang, t, x) for (i, lang, w, _), o in zip(Q, O) for t, x in read_texts(o[0], w, lang)] + [(i, s["doc_lang"], s["doc"], -1) for i, s in enumerate(S) if s["self"]]
        T = sorted({(t[0], t[2]): t for t in T}.values(), key=lambda t: t[0]); P = [np.zeros(len(S[i]["labels"])) for i, *_ in T]
        for r in range(2):   # two label orders per set; sorted by set, so the option list is a cached prefix
            od = [random.Random(f"{SH} {c} {i} {r}").sample(range(len(s["labels"])), len(s["labels"])) for i, s in enumerate(S)]
            ids = [tok.apply_chat_template([{"role": "user", "content": score_prompt(S[i], od[i], t)}], tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for i, _, t, _ in T]
            for (i, *_), p, o in zip(T, P, llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)):
                q = np.full(len(od[i]), 1e-5)
                for v in o.outputs[0].logprobs[0].values():
                    a = v.decoded_token.strip(); k = LET.find(a) if len(a) == 1 else -1
                    if 0 <= k < len(q): q[od[i][k]] += math.exp(v.logprob)
                p += q / q.sum() / 2
        for (i, lang, t, x), p in zip(T, P):
            s = S[i]; rows.append(dict(sid=f"{SH}-{c}-{i}", kind=s["kind"].split(",")[0].split(" (")[0], style=s["style"], label_lang=s["label_lang"], template=s["template"], labels=s["labels"], means=s["means"], text=t, lang=lang, intended=x, probs=p.round(5).tolist()))
        d = pd.DataFrame(rows); d.to_parquet(f"{out}/rows_{SH}.parquet"); z = d[d.intended >= 0]
        print(f"{c + 1500} excerpts, {d.sid.nunique()} sets, {len(d)} texts; teacher agrees with the writer {np.mean([np.argmax(p) == x for p, x in zip(z.probs, z.intended)]):.3f}", flush=True)
    from common import hard_exit
    hard_exit()
