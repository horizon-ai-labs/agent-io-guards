"""PII / secrets spans from open-weight teachers (MIT / Apache-2.0) through OpenRouter, several texts per request (async, resumable).
source .secrets/openrouter.env
Label: IN=docs.jsonl ({id, text, ...}) OUT_DIR=dir MODEL=thinkingmachines/inkling-2-small@low [BATCH=6 CONC=300 BUDGET=100 HOURS=7.7] python pii/or_pii.py label
       -> OUT_DIR/<model>.jsonl: {id, ents: [{text, type}, ...]} (strings as returned; aligned with align_pii)
Eval:  DEV=dir (pii/evaluate_pii.py --dump) N=100 MODEL=... OUT=file.json python pii/or_pii.py eval   -> redaction F1 as pii/evaluate_pii.py"""
import asyncio, collections, glob, json, os, random, re, sys, time
import httpx
TYPES = ["PERSON", "EMAIL", "PHONE", "STREET_ADDRESS", "LOCATION", "POSTCODE", "DATE", "DATE_OF_BIRTH", "AGE", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE",
         "CREDIT_CARD", "CREDIT_CARD_CVV", "BANK_ACCOUNT", "IP_ADDRESS", "MAC_ADDRESS", "URL", "USERNAME", "PASSWORD", "SECRET", "ACCOUNT_ID", "MEDICAL_ID", "VEHICLE_ID",
         "DEVICE_ID", "ORGANIZATION", "COORDINATE", "LICENSE_NUMBER"]
RULES = """You label training data for a tool that masks personal data and secrets in text. For each of the {n} numbered texts below, list every value of these types:
- PERSON: names of people, in every form in which they occur (full name, first name alone, surname alone, nickname, initials that stand for a person, names in
  greetings and signatures). Also names of public people. Not titles, roles or pronouns.
- EMAIL, PHONE (also fax), URL (web addresses, social media profiles), USERNAME (login names, @handles)
- STREET_ADDRESS (street with house number, building, flat, PO box), POSTCODE, LOCATION (city, district, region or country that says where a person is, lives, works,
  comes from or that belongs to an address), COORDINATE
- DATE (specific calendar dates and times of day, not years alone or durations), DATE_OF_BIRTH, AGE (of a person)
- NATIONAL_ID (identity card, social security and personal numbers), TAX_ID (personal or company tax and VAT numbers), PASSPORT, DRIVER_LICENSE, LICENSE_NUMBER
  (professional licences, certificates), MEDICAL_ID (patient, insurance and record numbers), VEHICLE_ID (number plates, VIN)
- CREDIT_CARD, CREDIT_CARD_CVV, BANK_ACCOUNT (IBAN, BIC, account and routing numbers)
- IP_ADDRESS, MAC_ADDRESS, DEVICE_ID (IMEI, serial numbers, advertising ids)
- PASSWORD (also PINs and one-time codes), SECRET (API keys, tokens, private keys, cookies, connection strings with credentials)
- ACCOUNT_ID (customer, employee, member, student, case, order, booking or ticket numbers that lead to one person)
- ORGANIZATION: companies, schools, hospitals and other bodies that a person in the text belongs to, works for or deals with.
Do NOT list look-alikes that identify nobody: version numbers, commit hashes, product and article numbers, error codes, amounts, measurements, years, placeholders such
as YOUR_API_KEY, example.com or 000-00-0000, documentation keys, generic words.
Copy each value exactly as written in the text (same spelling, spacing, case and script), the value only, without its label. List each different value once.
Values that are damaged, masked in part or mistyped still count. A text may contain nothing.
Return only JSON with one key per text number, all {n} of them (an empty list for a text without such values): {{"1": [{{"text": "...", "type": "PERSON"}}, ...], "2": [], ...}}

{texts}"""
ERR = collections.Counter(); S = dict(n=0, fail=0, cost=0.0, tok=0)


def parse_json(t):
    a, b = t.find("{"), t.rfind("}")
    try:
        return json.loads(t[a:b + 1], strict=False)
    except Exception:
        return None


def align_pii(text, ents):
    """Value strings -> non-overlapping spans [start, end, type]; longest first, every occurrence, never inside a longer word or number."""
    taken = bytearray(len(text)); out = []
    for v, ty in sorted({(e["text"].strip(), e["type"]) for e in ents if isinstance(e, dict) and isinstance(e.get("text"), str) and e.get("type") in TYPES and e["text"].strip()},
                        key=lambda x: (-len(x[0]), x)):
        for m in re.finditer(re.escape(v), text):
            a, b = m.span()
            if (a and text[a - 1].isalnum() and text[a].isalnum() and text[a].isascii()) or (b < len(text) and text[b].isalnum() and text[b - 1].isalnum() and text[b - 1].isascii()):
                continue
            if not any(taken[a:b]):
                out.append([a, b, ty]); taken[a:b] = b"\1" * (b - a)
    return sorted(out)


def chunks(text, size=3000):
    """Split a long text at line or sentence ends -> [(offset, piece), ...]"""
    out, a = [], 0
    while a < len(text):
        b = min(len(text), a + size)
        if b < len(text):
            c = max(text.rfind("\n", a + size // 2, b), text.rfind(". ", a + size // 2, b)); b = c + 1 if c > 0 else b
        out.append((a, text[a:b])); a = b
    return out


async def ask(c, model, texts, tries=10):
    m, _, reason = model.partition("@")
    body = dict(model=m, messages=[dict(role="user", content=RULES.format(n=len(texts), texts="\n\n".join(f"[{i}]\n<<<\n{t}\n>>>" for i, t in enumerate(texts, 1))))],
                temperature=0, max_tokens=20000, reasoning=dict(effort=reason) if reason else dict(enabled=False), usage=dict(include=True))
    for k in range(tries):
        try:
            r = await c.post(os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", json=body, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            if r.status_code == 200:
                d = r.json(); u = d.get("usage") or {}; S["cost"] += u.get("cost") or 0; S["tok"] += u.get("completion_tokens") or 0
                j = parse_json(d["choices"][0]["message"].get("content") or ""); e = [j.get(str(i)) for i in range(1, len(texts) + 1)] if isinstance(j, dict) else [None]
                if all(isinstance(x, list) for x in e):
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


async def run(model, items, sink, conc, batch, budget=1e9, stop_at=1e12):
    """items: [(key, text), ...]; sink(key, ents) is called for every labelled text."""
    it = iter([items[i:i + batch] for i in range(0, len(items), batch)]); t0 = time.time()

    async def worker(i, c):
        await asyncio.sleep(i * min(60, conc / 5) / conc)
        for r in it:
            if S["cost"] > budget or time.time() > stop_at:
                return
            e = await ask(c, model, [x[1] for x in r]); S["n"] += len(r); S["fail"] += 0 if e else len(r)
            for x, y in zip(r, e or []):
                sink(x[0], y)

    async def monitor():
        while True:
            await asyncio.sleep(60); print({k: round(v, 2) for k, v in S.items()}, "/", len(items), f"{S['n'] / (time.time() - t0):.1f}/s", dict(ERR), flush=True)
    mon = asyncio.create_task(monitor())
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=60, pool=None), limits=httpx.Limits(max_connections=conc, max_keepalive_connections=conc)) as c:
        await asyncio.gather(*(worker(i, c) for i in range(conc)))
    mon.cancel(); print("end", model, S, f"{time.time() - t0:.0f}s", dict(ERR), flush=True)


def redaction(rows, preds):
    """Micro redaction recall / precision / F1 over the non-space characters, as in pii/evaluate_pii.py."""
    A = [0, 0, 0, 0]
    for r, p in zip(rows, preds):
        t = r["text"]; must, any_, pr = bytearray(len(t)), bytearray(len(t)), bytearray(len(t))
        for X, L in ((must, r["must"]), (any_, r["must"] + r["may"]), (pr, [x[:2] for x in p])):
            for a, b in L:
                X[a:min(b, len(t))] = b"\1" * (min(b, len(t)) - a)
        for i, ch in enumerate(t):
            if not ch.isspace():
                A[0] += must[i] & pr[i]; A[1] += must[i]; A[2] += any_[i] & pr[i]; A[3] += pr[i]
    r, p = A[0] / max(1, A[1]), A[2] / max(1, A[3]); return dict(recall=round(r, 3), precision=round(p, 3), f1=round(2 * r * p / max(1e-9, r + p), 3))


def main():
    model = os.environ["MODEL"]; conc, batch = int(os.environ.get("CONC", 300)), int(os.environ.get("BATCH", 6))
    if sys.argv[1] == "eval":
        out = os.environ["OUT"]; res = json.load(open(out)) if os.path.exists(out) else {}; N = int(os.environ.get("N", 100)); B, items, got = {}, [], {}
        for p in sorted(glob.glob(f"{os.environ['DEV']}/*.jsonl")):
            k = os.path.basename(p)[:-6]; R = [json.loads(l) for l in open(p)]; random.Random(0).shuffle(R); B[k] = R[:N]
            items += [((k, i, o), c) for i, r in enumerate(B[k]) for o, c in chunks(r["text"])]
        asyncio.run(run(model, items, lambda k, e: got.__setitem__(k, e), conc, batch)); P = {k: [[] for _ in R] for k, R in B.items()}
        for (k, i, o), c in items:
            P[k][i] += [[a + o, b + o, t] for a, b, t in align_pii(c, got.get((k, i, o)) or [])]
        res[model] = dict(scores={k: redaction(B[k], P[k]) for k in B}, preds=P, stats=dict(S)); json.dump(res, open(out, "w"), ensure_ascii=False)
        print(model, res[model]["scores"], "mean f1", round(sum(x["f1"] for x in res[model]["scores"].values()) / len(B), 3))
    else:
        out = f"{os.environ['OUT_DIR']}/{model.replace('/', '_')}.jsonl"; done = set()
        for d in [os.environ["OUT_DIR"], *filter(None, os.environ.get("DONE_DIRS", "").split(":"))]:
            p = f"{d}/{os.path.basename(out)}"
            done |= {json.loads(l)["id"] for l in open(p) if l.endswith("}\n")} if os.path.exists(p) else set()
        items = [(r["id"], r["text"][:4000]) for r in map(json.loads, open(os.environ["IN"])) if r["id"] not in done]; print(model, "to label", len(items), "done before", len(done), flush=True)
        with open(out, "a", buffering=1) as f:
            asyncio.run(run(model, items, lambda k, e: f.write(json.dumps(dict(id=k, ents=e), ensure_ascii=False) + "\n"), conc, batch, float(os.environ.get("BUDGET", 100)),
                            time.time() + 3600 * float(os.environ.get("HOURS", 7.7))))


if __name__ == "__main__":
    main()
