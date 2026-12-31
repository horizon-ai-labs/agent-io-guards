"""Relabel web passages with several open-weight teachers (MIT / Apache-2.0) through OpenRouter.   (CPU job; resumable, async)
source .secrets/openrouter.env; IN=passages.parquet OUT_DIR=dir MODEL=thinkingmachines/inkling-2-small@low CONC=600 BUDGET=200 [BATCH=8] python ner/or_label.py
Rows are taken in file order (ner/select_passages.py interleaves the languages), so a run stopped by BUDGET (USD) or HOURS is still balanced.
-> OUT_DIR/<model>.jsonl: {pid, lang, raw: [{text, type}, ...]} (strings as returned; aligned later with ner/align2.py)"""
import asyncio, collections, json, os, random, sys, time
import httpx, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_ner import PROMPT, parse_json
model = os.environ["MODEL"]; m, _, reason = model.partition("@"); out = f"{os.environ['OUT_DIR']}/{model.replace('/', '_')}.jsonl"
budget, stop_at = float(os.environ.get("BUDGET", 1e9)), time.time() + 3600 * float(os.environ.get("HOURS", 7.7)); CONC = int(os.environ.get("CONC", 600))
URL = os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions"; H = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
BATCH = int(os.environ.get("BATCH", 1))   # passages per request (the API limits requests, not tokens)
RULES = PROMPT[PROMPT.index("List every named"):PROMPT.index("Return only JSON")].replace("in the text, in the order they appear", "in each of the {n} numbered texts below")
RULES += """Treat each text on its own, in its own language. Return only JSON with one key per text number, all {n} of them (an empty list for a text
without entities): {{"1": [{{"text": "...", "type": "PER|ORG|LOC|MISC"}}, ...], "2": [...], ...}}

{texts}"""
ERR = collections.Counter(); S = dict(n=0, fail=0, cost=0.0, tok=0)


def prompt(texts):
    if BATCH == 1:
        return PROMPT.format(text=texts[0][:3000])
    return RULES.format(n=len(texts), texts="\n\n".join(f"[{i}]\n<<<\n{t[:3000]}\n>>>" for i, t in enumerate(texts, 1)))


def answers(j, n):
    """Entity lists of the n texts, or None if one is missing or malformed."""
    if BATCH == 1:
        return [j["entities"]] if isinstance(j, dict) and isinstance(j.get("entities"), list) else None
    r = [j.get(str(i)) for i in range(1, n + 1)] if isinstance(j, dict) else [None]
    r = [x.get("entities") if isinstance(x, dict) else x for x in r]
    return r if all(isinstance(x, list) for x in r) else None


async def ask(c, texts, tries=10):
    body = dict(model=m, messages=[dict(role="user", content=prompt(texts))], temperature=0, max_tokens=(1500 + (6000 if reason else 0)) * (1 if BATCH == 1 else 3),
                reasoning=dict(effort=reason) if reason else dict(enabled=False), usage=dict(include=True))
    for k in range(tries):
        try:
            r = await c.post(URL, json=body, headers=H)
            if r.status_code == 200:
                d = r.json(); u = d.get("usage") or {}; S["cost"] += u.get("cost") or 0; S["tok"] += u.get("completion_tokens") or 0
                e = answers(parse_json(d["choices"][0]["message"].get("content") or ""), len(texts))
                if e is not None:
                    return e
                ERR["parse"] += 1
            else:
                ERR[r.status_code] += 1
                if r.status_code in (401, 402, 403, 404):
                    return None
        except Exception as e:
            ERR[f"{type(e).__name__} {str(e)[:60]}"] += 1
        await asyncio.sleep(min(60, 2 ** k) * random.uniform(.5, 1.5))
    return None


async def main():
    done = set()
    for d in [os.environ["OUT_DIR"], *filter(None, os.environ.get("DONE_DIRS", "").split(":"))]:
        p = f"{d}/{os.path.basename(out)}"
        if os.path.exists(p):
            done |= {json.loads(l)["pid"] for l in open(p) if l.endswith("}\n")}
    df = pd.read_parquet(os.environ["IN"]).head(int(os.environ.get("MAX", 10 ** 9))); df = df[~df.pid.isin(done)]
    print(model, "to label", len(df), "done before", len(done), flush=True); t0 = time.time(); rows = list(df.itertuples()); it = iter([rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]); f = open(out, "a")

    async def worker(i, c):
        await asyncio.sleep(i * 60 / CONC)   # ramp up over a minute
        for r in it:
            if S["cost"] > budget or time.time() > stop_at:
                return
            e = await ask(c, [x.text for x in r]); S["n"] += len(r)
            if e is None:
                S["fail"] += len(r)
            for x, y in zip(r, e or []):
                f.write(json.dumps(dict(pid=int(x.pid), lang=x.lang, raw=y), ensure_ascii=False) + "\n")
    async def monitor():
        while True:
            await asyncio.sleep(60); f.flush(); print({k: round(v, 2) for k, v in S.items()}, f"{S['n'] / (time.time() - t0):.1f}/s", dict(ERR), flush=True)
    mon = asyncio.create_task(monitor())
    async with httpx.AsyncClient(timeout=httpx.Timeout(240 if BATCH == 1 else 600, connect=60, pool=None), limits=httpx.Limits(max_connections=CONC, max_keepalive_connections=CONC)) as c:
        await asyncio.gather(*(worker(i, c) for i in range(CONC)))
    mon.cancel(); f.close(); print("end", S, f"{time.time() - t0:.0f}s", dict(ERR), flush=True)


asyncio.run(main())
