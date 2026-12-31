"""NER teachers through OpenRouter (permissively licensed open-weight models only: MIT / Apache). Same prompts and alignment as ner/teacher_ner.py.
Compare on dev: source .secrets/openrouter.env; python ner/or_teacher.py eval OUT.json ner/uner/dev N_PER_SET MODEL[@reason][,MODEL...]  (PROMPT_V=1|2)
Key and endpoint are read from OPENROUTER_API_KEY / OPENROUTER_BASE_URL and never printed. Spend is summed from the API's usage field."""
import collections, concurrent.futures as cf, glob, json, os, random, sys, threading, time, urllib.error, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_ner import PROMPT, align, parse_json
KEY = os.environ["OPENROUTER_API_KEY"]; COST, ERR = {}, collections.Counter(); LOCK = threading.Lock()


def ask(model, text, tries=5, max_tokens=1500):
    m, _, reason = model.partition("@")
    body = dict(model=m, messages=[dict(role="user", content=PROMPT.format(text=text[:3000]))], temperature=0, max_tokens=max_tokens + (6000 if reason else 0),
                reasoning=dict(effort=reason) if reason else dict(enabled=False), usage=dict(include=True))
    for k in range(tries):
        try:
            r = urllib.request.Request(os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                       {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(r, timeout=180).read()); u = d.get("usage") or {}
            with LOCK:
                COST[model] = COST.get(model, 0) + (u.get("cost") or 0)
            j = parse_json(d["choices"][0]["message"].get("content") or "")
            if isinstance(j, dict) and isinstance(j.get("entities"), list):
                return align(text, j["entities"])
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 402, 404) and k == 0:
                print(model, "HTTP", e.code, e.read()[:200], flush=True)
            ERR[e.code] += 1
            if e.code in (401, 402, 404):
                return None
            if e.code == 429:
                time.sleep(float(e.headers.get("Retry-After") or 0) + random.uniform(1, 20))
        except Exception as e:
            ERR[type(e).__name__] += 1
        time.sleep(2 ** min(k, 5) * random.uniform(.5, 1.5))
    return None


def spans(tags):
    out, cur = set(), None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (cur and t[2:] != cur[1]):
            if cur:
                out.add((cur[0], i, cur[1])); cur = None
        if t != "O" and cur is None:
            cur = (i, t[2:])
    return out


def load(ev, n):
    R = []
    for p in sorted(glob.glob(f"{ev}/*.parquet")):
        name = os.path.basename(p)[:-8]; df = pd.read_parquet(p)
        if "gsdsimp" in name or sum(t.startswith("B-") for s in df.tags for t in s) < 100:
            continue
        for toks, tags in zip(df.tokens.head(n), df.tags.head(n)):
            o, t = [], ""
            for w in toks:
                if t and not name.endswith(("_zh", "_ja", "_th")):
                    t += " "
                o.append((len(t), len(t) + len(w))); t += w
            R.append((name, t, o, spans(tags)))
    return R


def f1s(R, P):
    c = {}
    for (name, _, o, g), ents in zip(R, P):
        tags = ["O"] * len(o)
        for a, b, ty in (ents or []):
            if ty == "MISC":
                continue
            first = True
            for k, (wa, wb) in enumerate(o):
                if wa < b and wb > a:
                    tags[k] = ("B-" if first else "I-") + ty; first = False
        pr = spans(tags); x = c.setdefault(name, [0, 0, 0]); x[0] += len(g & pr); x[1] += len(pr - g); x[2] += len(g - pr)
    return {k: 2 * a / max(1, 2 * a + b + d) for k, (a, b, d) in c.items()}


if __name__ == "__main__":
    out, ev, n, models = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].split(",")
    R = load(ev, n); res = json.load(open(out)) if os.path.exists(out) else {}; print(len(R), "sentences", flush=True)
    for m in models:
        t0 = time.time()
        with cf.ThreadPoolExecutor(64) as ex:
            P = list(ex.map(lambda r: ask(m, r[1]), R))
        s = f1s(R, P); fail = sum(p is None for p in P)
        res[f"{m}|v{os.environ.get('PROMPT_V', '1')}"] = dict(f1=s, _uner=float(np.mean(list(s.values()))), fail=fail, cost=COST.get(m, 0), n=len(R), preds=P)
        print(m, "uner", round(float(np.mean(list(s.values()))), 4), "fail", fail, "cost $%.3f" % COST.get(m, 0), f"{time.time() - t0:.0f}s", {k[5:-3]: round(v, 3) for k, v in s.items()}, flush=True)
        json.dump(res, open(out, "w"), ensure_ascii=False)
