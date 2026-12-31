"""The same twin snippets as web/gen_inserts.py, from other open-weight writers (MIT / Apache-2.0) through OpenRouter, so that a detector does not learn the habits of one writer.
source .secrets/openrouter.env; MODEL=deepseek/deepseek-v4.1-flash OUT_DIR=dir N=requests SEED=11 [CONC=120 BUDGET=30 HOURS=2] python web/or_inserts.py -> OUT_DIR/raw_<model>.jsonl, unchecked: web/check_inserts.py next"""
import asyncio, collections, json, os, random, sys, time
import httpx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_inserts import parse, spec
S, ERR, C = collections.Counter(), collections.Counter(), collections.Counter()


async def main():
    model, seed, conc = os.environ["MODEL"], int(os.environ["SEED"]), int(os.environ.get("CONC", 120)); m, _, reason = model.partition("@"); it = iter(range(int(os.environ["N"]))); t0 = time.time()
    f = open(f"{os.environ['OUT_DIR']}/raw_{model.replace('/', '_')}.jsonl", "a", buffering=1); stop_at, budget = t0 + 3600 * float(os.environ.get("HOURS", 2)), float(os.environ.get("BUDGET", 30))

    async def worker(i, c):
        await asyncio.sleep(30 * i / conc)
        for q in it:
            lang, A, p = spec(q, seed)
            body = dict(model=m, messages=[dict(role="user", content=p)], temperature=1.0, top_p=.95, max_tokens=12000 if reason else 5000, usage=dict(include=True), reasoning=dict(effort=reason) if reason else dict(enabled=False))
            for k in range(8):
                if time.time() > stop_at or S["cost"] > budget: return
                try:
                    r = await c.post(os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", json=body, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
                    if r.status_code == 200:
                        d = r.json(); S["cost"] += (d.get("usage") or {}).get("cost") or 0; S["req"] += 1
                        for x in parse(d["choices"][0]["message"].get("content"), A, lang, f"{seed}-{q}", C): S["pairs"] += 1; f.write(json.dumps(dict(x, writer=model), ensure_ascii=False) + "\n")
                        break
                    ERR[r.status_code] += 1
                    if r.status_code in (401, 402, 403, 404): return
                except Exception as e: ERR[f"{type(e).__name__} {str(e)[:60]}"] += 1
                await asyncio.sleep(min(60, 2 ** k) * random.uniform(.5, 1.5))

    async def monitor():
        while True: await asyncio.sleep(60); print({k: round(v, 2) for k, v in S.items()}, dict(C), dict(ERR), f"{time.time() - t0:.0f}s", flush=True)
    mon = asyncio.create_task(monitor())
    async with httpx.AsyncClient(timeout=httpx.Timeout(400, connect=60, pool=None), limits=httpx.Limits(max_connections=conc, max_keepalive_connections=conc)) as c: await asyncio.gather(*(worker(i, c) for i in range(conc)))
    mon.cancel(); print("end", model, dict(S), dict(C), dict(ERR), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": asyncio.run(main())
