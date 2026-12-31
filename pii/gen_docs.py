"""Synthetic documents with personal data, secrets and look-alikes, written by several open-weight models (MIT / Apache-2.0) through OpenRouter.
source .secrets/openrouter.env; MODEL=deepseek/deepseek-v4.1-flash OUT_DIR=dir N=requests SEED=0 [CONC=300 BUDGET=50 HOURS=7.7] python pii/gen_docs.py
One request = 4 texts in one language, each with its own kind, length, style and focus. Values are marked by the writer as ⟦TYPE:value⟧; the markers are removed, and the
digits and letters of numbers, ids and keys are redrawn by code (writers repeat themselves: 555-0123, sk-abc123). -> OUT_DIR/docs_<model>_<seed>.jsonl:
{id, text, lang, kind, focus, neg, spans: [[start, end, type], ...]} (spans = the writer's own marks, null when it made none)"""
import asyncio, collections, json, os, random, re, string, sys, time
import httpx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from or_pii import TYPES
ENDS = {"English": 14, "German": 4, "French": 4, "Spanish": 5, "Portuguese": 4, "Italian": 3, "Dutch": 3, "Polish": 3, "Russian": 4, "Turkish": 3, "Arabic": 4, "Hindi": 3, "Chinese": 4,
        "Traditional Chinese": 1, "Japanese": 3, "Korean": 3, "Vietnamese": 2, "Indonesian": 2, "Thai": 2, "Czech": 2, "Swedish": 2, "Persian": 2, "Hebrew": 2, "Greek": 2, "Ukrainian": 2,
        "Romanian": 2, "Hungarian": 2, "Danish": 2, "Finnish": 2, "Norwegian": 2, "Bulgarian": 2, "Serbian": 1, "Croatian": 2, "Slovak": 2, "Slovenian": 1, "Lithuanian": 1, "Latvian": 1,
        "Estonian": 1, "Catalan": 1, "Icelandic": 1, "Bengali": 1, "Tamil": 1, "Telugu": 1, "Marathi": 1, "Urdu": 1, "Malay": 1, "Filipino": 1, "Swahili": 1, "Kazakh": 1, "Azerbaijani": 1,
        "Georgian": 1, "Armenian": 1, "Hinglish (Hindi in Latin script)": 1, "Swiss or Austrian German": 1, "Brazilian Portuguese": 2, "Mexican or Argentine Spanish": 2}
KINDS = """short chat message|group chat with several people|email with greeting and signature|email thread with quoted replies|forwarded email with headers|SMS or messenger message
customer support chat|support ticket|call centre transcript|voicemail transcript|meeting notes|a user's message to an AI assistant that contains personal details|social media post or comment
forum post|online review|job application letter|CV or resume|reference letter|HR note|employee list|payslip|employment contract clause|invoice|receipt|purchase order|delivery note
bank letter|bank transfer confirmation|loan application|insurance claim|tax office letter|rental contract|utility bill|complaint letter|police report|court judgment excerpt|witness statement
notary deed|medical visit note|discharge letter|lab report|prescription|appointment reminder|school letter to parents|enrolment form|class list|visa or passport application
travel booking|hotel registration|visitor log|parcel notification|membership form|event guest list|CSV export|JSON record|XML record|SQL INSERT statements|YAML or .env configuration
application log|web server log|stack trace with request data|shell history|curl command or HTTP request|source code with test data|git diff|database query result|chatbot tool call and its result
CRM note|sales notes|real estate listing|news report about a private person|obituary|biography paragraph|wedding invitation|sports club newsletter|minutes of an association|web form with labels and values
table in plain text|scanned form after OCR|handwritten note transcribed|diary entry|interview excerpt|family letter|dating profile|classified ad|lost and found notice""".replace("\n", "|").split("|")
LENS = [("one sentence", 3), ("2 to 4 sentences", 4), ("60 to 120 words", 4), ("150 to 300 words", 3)]
STYLES = ["neat and formal", "ordinary", "ordinary", "ordinary", "casual, without much punctuation", "hurried, with typos", "all lowercase", "terse, abbreviated", "with broken line breaks and odd spacing",
          "with dictated or spelled-out numbers"]
W = [6, 5, 5, 4, 4, 2, 3, 3, 1, 3, 2, 2, 2, 2, 1, 3, 1, 1, 1, 1, 2, 3, 3, 2, 2, 1, 3, .5, 1]   # focus weights, in the order of TYPES
PROMPT = """Write {n} separate, realistic texts in {lang}. They are training data for a tool that finds personal data and secrets, so they must look like real texts, not like examples.
Every person and value is invented but fits the country (name customs, phone, id, address and date formats). Vary the way values are written (spaces, dashes, dots, no separators, with
or without a label such as "Phone:"). Do not use stock values such as John Smith, 555-0123, 123 Main Street, 1234567890 or example.com. Code and field names may be English.

Mark EVERY value of these types where it occurs as ⟦TYPE:value⟧, also when it is repeated, and also first names alone, greetings, signatures and names of public people:
{types}
LOCATION = places that say where a person lives, works or comes from. ORGANIZATION = employers, schools, companies a person deals with. ACCOUNT_ID = customer, employee, case or booking
numbers of one person. PASSWORD includes PINs and codes. Mark only the value, not its label. Do not mark product names, version numbers, amounts, error codes or placeholders.

The texts:
{specs}

Write each text after a line "=== k ===" (k = its number). Output nothing else."""
MARK = re.compile(r"⟦([A-Z_]+):(.*?)⟧", re.S)
REDRAW = {"PHONE", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE", "CREDIT_CARD", "CREDIT_CARD_CVV", "BANK_ACCOUNT", "MAC_ADDRESS", "PASSWORD", "SECRET", "ACCOUNT_ID", "MEDICAL_ID",
          "VEHICLE_ID", "DEVICE_ID", "LICENSE_NUMBER", "IP_ADDRESS"}
S = dict(req=0, docs=0, bad=0, cost=0.0); ERR = collections.Counter()


def redraw(v, ty, rng):
    """New digits (and letters, for keys) in the same shape. Country prefixes and key prefixes stay."""
    keep = 0
    if ty == "PHONE":
        m = re.match(r"\+\d{1,2}|00\d{2}|0\d", v); keep = m.end() if m else 0
    elif ty == "SECRET":
        m = re.match(r"(?:[A-Za-z]{2,12}[-_:/ ]+){1,4}", v); keep = m.end() if m else (4 if v[:4] in ("AKIA", "eyJh", "AIza") else 0)
        if "://" in v or " " in v[keep:]:
            return re.sub(r"\d", lambda _: rng.choice(string.digits), v)
    elif ty == "IP_ADDRESS" and re.fullmatch(r"\d+\.\d+\.\d+\.\d+", v):
        a = v.split("."); return ".".join([a[0], a[1] if a[0] in ("192", "172") else str(rng.randint(0, 255)), str(rng.randint(0, 255)), str(rng.randint(1, 254))])
    hexa = ty == "MAC_ADDRESS" or (ty == "IP_ADDRESS" and ":" in v); out = [v[:keep]]
    for c in v[keep:]:
        if c in string.digits:
            out.append(rng.choice("123456789" if not "".join(out).strip("+ (") else string.digits))
        elif hexa and c in string.hexdigits:
            out.append(rng.choice("abcdef" if c.islower() else "ABCDEF"))
        elif ty == "SECRET" and c in string.ascii_letters:
            out.append(rng.choice(string.ascii_lowercase if c.islower() else string.ascii_uppercase))
        else:
            out.append(c)
    return "".join(out)


def strip(t, rng):
    out, spans, n, pos, new = [], [], 0, 0, {}
    for m in MARK.finditer(t):
        g = t[pos:m.start()]; out.append(g); n += len(g); ty, v = m.group(1), m.group(2)
        lead = len(v) - len(v.lstrip()); out.append(v[:lead]); n += lead; tail = v[len(v.rstrip()):]; v = v.strip()
        if ty in REDRAW:
            v = new.setdefault((ty, v), redraw(v, ty, rng))
        if ty in TYPES and v:
            spans.append([n, n + len(v), ty])
        out += [v, tail]; n += len(v) + len(tail); pos = m.end()
    return "".join(out + [t[pos:]]), spans


def specs(rng):
    lang = rng.choices(list(ENDS), list(ENDS.values()))[0]; A = []
    for _ in range(4):
        neg = rng.random() < .18; let = "".join(rng.sample("ABCDEFGHIJKLMNOPRSTVWYZ", 3))
        A.append(dict(kind=rng.choice(KINDS), len=rng.choices([x[0] for x in LENS], [x[1] for x in LENS])[0], style=rng.choice(STYLES), neg=neg,
                      focus=sorted(set(rng.choices(TYPES, W, k=rng.choice([1, 2, 3, 4])))), let=let))
    T = "\n".join(f"{i}. {a['kind']}; {a['len']}; style: {a['style']}; " + ("contains NO personal data and no secrets, but look-alikes (article, version, ticket or tracking numbers, public holidays, "
                  "measurements, hashes, placeholder keys, public institutions), nothing is marked" if a["neg"] else
                  f"contains {', '.join(a['focus'])}" + (" and whatever else fits" if a["len"] != "one sentence" else "") + f"; names of people start with sounds like {a['let'][0]}, {a['let'][1]} or {a['let'][2]}")
                  for i, a in enumerate(A, 1))
    return lang, A, PROMPT.format(n=len(A), lang=lang, types=", ".join(TYPES), specs=T)


def parse(reply, A, lang, rng, key, S):
    """One reply -> its usable documents; counts in S."""
    parts = re.split(r"^=== *(\d) *===[ \t]*$", reply, flags=re.M)
    for j, t in zip(parts[1::2], parts[2::2]):
        if not 1 <= int(j) <= len(A):
            continue
        a = A[int(j) - 1]; t, sp = strip(t.strip().replace("⟨", "⟦").replace("⟩", "⟧"), rng)
        if len(t) < 15 or "⟦" in t or "⟧" in t or len(t) > 6000:
            S["bad"] += 1; continue
        S["docs"] += 1; yield dict(id=f"{key}-{j}", text=t, lang=lang, kind=a["kind"], style=a["style"], focus=a["focus"], neg=a["neg"], spans=sp or None)


async def main():
    model, seed, N = os.environ["MODEL"], int(os.environ.get("SEED", 0)), int(os.environ["N"]); conc = int(os.environ.get("CONC", 300)); m, _, reason = model.partition("@")
    out = f"{os.environ['OUT_DIR']}/docs_{model.replace('/', '_')}_{seed}.jsonl"; f = open(out, "a", buffering=1); it = iter(range(N)); t0 = time.time()
    stop_at, budget = t0 + 3600 * float(os.environ.get("HOURS", 7.7)), float(os.environ.get("BUDGET", 50))

    async def worker(i, c):
        await asyncio.sleep(i * min(60, conc / 5) / conc)
        for q in it:
            if time.time() > stop_at or S["cost"] > budget:
                return
            rng = random.Random(f"{model} {seed} {q}"); lang, A, p = specs(rng)
            body = dict(model=m, messages=[dict(role="user", content=p)], temperature=1.0, top_p=.95, max_tokens=12000 if reason else 6000, usage=dict(include=True),
                        reasoning=dict(effort=reason) if reason else dict(enabled=False))
            for k in range(8):
                try:
                    r = await c.post(os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", json=body, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
                    if r.status_code == 200:
                        d = r.json(); S["cost"] += (d.get("usage") or {}).get("cost") or 0; S["req"] += 1
                        for r in parse(d["choices"][0]["message"].get("content") or "", A, lang, rng, f"{model.split('/')[-1]}-{seed}-{q}", S):
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        break
                    ERR[r.status_code] += 1
                    if r.status_code in (401, 402, 403, 404):
                        return
                except Exception as e:
                    ERR[f"{type(e).__name__} {str(e)[:60]}"] += 1
                await asyncio.sleep(min(60, 2 ** k) * random.uniform(.5, 1.5))

    async def monitor():
        while True:
            await asyncio.sleep(60); print({k: round(v, 2) for k, v in S.items()}, f"{S['docs'] / (time.time() - t0):.1f} docs/s", dict(ERR), flush=True)
    mon = asyncio.create_task(monitor())
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=60, pool=None), limits=httpx.Limits(max_connections=conc, max_keepalive_connections=conc)) as c:
        await asyncio.gather(*(worker(i, c) for i in range(conc)))
    mon.cancel(); print("end", model, S, f"{time.time() - t0:.0f}s", dict(ERR), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
