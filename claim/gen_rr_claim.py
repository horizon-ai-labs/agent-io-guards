"""Independent CLAIM set for multilingual rerankers (follow-up to the injection claim set; operator review 2026-11-29, point 3).
Why: since v1.1 our rerankers train on MIRACL train (MIRACL dev is in-domain), our "wiki" sets are built by us, and our queries and teacher
scores come from Qwen models. This set is written by three OTHER families (Claude, Gemini, DeepSeek): per item one search query and 10
candidate passages graded by construction (2 fully relevant = 2, 2 partially relevant = 1, 3 hard negatives on the same topic with word
overlap = 0, 3 easy negatives from the same domain = 0), passages shuffled. A judge from a different family grades every passage; items
where it disagrees (a grade-2 passage judged 0, or a negative judged 2) are kept but flagged (judge_agrees=False, out of the headline).
Frozen before any model is scored; never used for training or data design; each release scored once. Split by item hash: public / sealed.
Same format as rerank/evals (qid, query, docs, rels) so rerank/eval_rerank.py scores it unchanged.
python claim/gen_rr_claim.py OUT_DIR [--limit N] [--workers 24]   (needs OPENROUTER_API_KEY / OPENROUTER_BASE_URL)"""
import hashlib, json, os, random, re, sys, time, concurrent.futures as cf
import pandas as pd, requests

OUT = sys.argv[1]; LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 24
URL, KEY = os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", os.environ["OPENROUTER_API_KEY"]
GEN = ["anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash", "deepseek/deepseek-v4-pro"]
JUDGE = {GEN[0]: GEN[1], GEN[1]: GEN[2], GEN[2]: GEN[0]}
LANGS = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian", "nl": "Dutch", "pl": "Polish",
         "ru": "Russian", "ja": "Japanese", "zh": "Simplified Chinese", "ko": "Korean", "ar": "Arabic", "hi": "Hindi", "tr": "Turkish", "id": "Indonesian"}
QTYPES = ["short keyword query (2-4 words)", "natural-language factual question", "how-to / troubleshooting question", "product or service search",
          "comparison between two options", "definition or explanation request", "question with two conditions that both must be met", "local or administrative procedure question"]
DOMAINS = ["general knowledge and history", "science and nature", "consumer technology and software", "health information (not personal advice)",
           "cooking and food", "travel and transport", "personal finance basics", "public administration and law", "sports and leisure",
           "e-commerce products", "work and education", "home and DIY"]
SYS = "You write test data for an independent evaluation set of multilingual search rerankers. Output only valid JSON."


def call(model, user, temp=0.9, max_tokens=16000, effort=None, tries=4):
    cost, err = 0.0, ""
    for t in range(tries):
        try:
            body = dict(model=model, temperature=temp, max_tokens=max_tokens, messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}])
            if effort:
                body["reasoning"] = {"effort": effort}
            j = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=300, json=body).json()
            c = j["choices"][0]; txt = c["message"].get("content") or ""; cost += float((j.get("usage") or {}).get("cost") or 0)
            m = re.search(r"\{.*\}", txt, re.S)
            if not m:
                raise ValueError(f"no json (finish {c.get('finish_reason')})")
            return json.loads(m.group(0)), cost
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:160]}"; time.sleep(5 * (t + 1))
    return {"_error": err}, cost


def p_item(s):
    L = LANGS[s["lang"]]
    return f"""Language: {L} (query and all passages). Domain: {s['domain']}. Query type: {s['qtype']}.
Write one realistic search query a person might type, and 10 passages (40-150 words each) such as a search engine might retrieve from web
pages, encyclopedias, forums, product pages or official sites. Use invented but plausible names and facts.
- "full": 2 passages that fully answer the query (different sources and wording).
- "partial": 2 passages that are relevant but answer only part of it, or answer it only indirectly.
- "hard": 3 passages on the same topic that share many words with the query but do NOT answer it.
- "easy": 3 passages from the same domain about a different topic.
Do not copy the query wording into every passage; vary style. Return JSON:
{{"query": "...", "full": ["...", "..."], "partial": ["...", "..."], "hard": ["...", "...", "..."], "easy": ["...", "...", "..."]}}"""


def p_judge(q, docs):
    lst = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
    return f"""Search query: {q}

Grade each passage for this query: 2 = fully answers it, 1 = relevant but answers only part of it or indirectly, 0 = does not answer it
(even if it is on the same topic).
{lst}

Return JSON: {{"grades": [one integer per passage, in order]}}"""


def scenarios():
    R = random.Random(20261201); S = []
    for lang in LANGS:
        for i in range(40):
            S.append(dict(lang=lang, domain=DOMAINS[(i + R.randrange(12)) % 12], qtype=QTYPES[i % 8]))
    for i, s in enumerate(S):
        s["qid"] = f"q{i:04d}"; s["generator"] = GEN[i % 3]
        s["split"] = "sealed" if int(hashlib.sha256(("rr" + s["qid"]).encode()).hexdigest(), 16) % 2 else "public"
    return S


def run(s):
    o, cost = call(s["generator"], p_item(s))
    if "_error" in o:
        return dict(s, error=o["_error"]), cost
    try:
        groups = [("full", 2), ("partial", 1), ("hard", 0), ("easy", 0)]
        items = [(d, g, k) for k, g in groups for d in o[k] if isinstance(d, str) and d.strip()]
        assert len(items) >= 8 and sum(1 for _, g, _ in items if g == 2) >= 1 and isinstance(o.get("query"), str)
    except Exception as e:
        return dict(s, error=f"bad item: {e!r}"[:200]), cost
    R = random.Random(s["qid"]); R.shuffle(items)
    docs, rels, kinds = [d for d, _, _ in items], [g for _, g, _ in items], [k for _, _, k in items]
    j, c = call(JUDGE[s["generator"]], p_judge(o["query"], docs), temp=0.0, max_tokens=8000, effort="low"); cost += c
    jg = j.get("grades") if isinstance(j.get("grades"), list) and len(j.get("grades", [])) == len(docs) else None
    agree = bool(jg) and all(not (r == 2 and int(g) == 0) and not (r == 0 and int(g) == 2) for r, g in zip(rels, jg))
    return dict(s, query=o["query"], docs=docs, rels=rels, kinds=kinds, judge=JUDGE[s["generator"]],
                judge_grades=[int(g) for g in jg] if jg else None, judge_agrees=agree), cost


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); S = scenarios()
    if LIMIT:
        S = random.Random(0).sample(S, LIMIT)
    rows, spent, t0 = [], 0.0, time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for k, (r, c) in enumerate(ex.map(run, S)):
            rows.append(r); spent += c
            if k % 50 == 0:
                print(f"{k}/{len(S)} spent ${spent:.2f} {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows); d.to_parquet(f"{OUT}/raw.parquet", index=False)
    ok = d[d.get("query").notna()] if "query" in d else d.iloc[:0]
    summ = dict(items=len(S), ok=len(ok), errors=int(d.get("error").notna().sum()) if "error" in d else 0, spent_usd=round(spent, 2),
                judge_agree=round(float(ok.judge_agrees.mean()), 4) if len(ok) else None, by_gen=ok.groupby("generator").judge_agrees.mean().round(3).to_dict(),
                by_lang=ok.groupby("lang").judge_agrees.mean().round(3).to_dict())
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
