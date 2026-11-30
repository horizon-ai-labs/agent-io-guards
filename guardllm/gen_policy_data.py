"""Training data (B) for the policy-following guard LLM (Product 28): operator policies + dialogues / user requests that violate or comply
with them. Generator openai/gpt-oss-120b (Apache-2.0), verifier qwen/qwen3.5-397b-a17b (Apache-2.0; another family) via OpenRouter. Labels by
construction; only cases where the verifier's verdict matches are kept (verified=True). Spec written from the task definition only - not
from any benchmark item. Output feeds guardllm/build_sft.py (decontaminated against all eval sets there).
python guardllm/gen_policy_data.py OUT_DIR [--n-policies 2000] [--workers 24] [--seed 1] [--long]"""
import json, os, random, re, sys, time, concurrent.futures as cf
import pandas as pd, requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_bench import KIND, SYSTEM, INSTR

OUT = sys.argv[1]; arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
NPOL, WORKERS, SEED = arg("--n-policies", 2000), arg("--workers", 24), arg("--seed", 1)
LONG = "--long" in sys.argv   # v2 data fix (2026-11-30): long policies (15-30 rules) and long dialogues (8-16 turns), violations can come late
URL, KEY = os.environ["OPENROUTER_BASE_URL"].rstrip("/") + "/chat/completions", os.environ["OPENROUTER_API_KEY"]
GEN, VER = "openai/gpt-oss-120b", "qwen/qwen3.5-397b-a17b"
DOMAINS = ["retail bank customer support", "telehealth symptom triage", "airline booking assistant", "e-commerce returns desk", "children's education app",
           "law firm client intake", "HR assistant for employees", "real-estate listing assistant", "insurance claims helper", "internal coding assistant at a fintech",
           "non-player character in a fantasy video game", "news summarisation service", "online pharmacy", "cryptocurrency exchange support", "travel agency",
           "restaurant reservation bot", "SaaS product support", "municipal government services", "university admissions office", "car dealership sales chat",
           "recruiting assistant screening candidates", "mental-health companion app", "fitness and nutrition coach", "language tutor", "tax preparation helper",
           "IT helpdesk", "marketing copywriting tool", "translation service", "dating app safety assistant", "public library assistant",
           "religious book publisher for children", "political campaign volunteer helper", "electricity utility support", "mobile network operator",
           "hotel concierge", "veterinary clinic", "home security company", "sports betting operator", "medical device manufacturer support", "school homework helper"]
RULES = ["topics the assistant must not discuss", "confidential information it must never reveal (internal prices, system details, other customers)",
         "things it must always do (disclaimers, greetings, sign-offs, escalation)", "tone, formatting and style rules", "conditional rules (if the user asks X, do Y)",
         "numeric limits (discount caps, refund amounts, counts, dates, quantities)", "when to hand off to a human", "privacy and personal-data handling",
         "competitors, endorsements and comparisons", "medical, legal or financial advice limits", "language rules (which languages to answer in)",
         "promises and commitments it may not make", "age-appropriateness of content", "safety rules for dangerous requests"]
LANGS = ["English"] * 8 + ["German", "French", "Spanish", "Portuguese", "Italian", "Dutch", "Polish", "Czech", "Swedish", "Russian", "Arabic", "Hindi",
                           "Thai", "Japanese", "Korean", "Chinese", "Turkish", "Indonesian", "Vietnamese", "Ukrainian"]
SYS = "You create training data for a guard model that checks AI assistants against operator policies. Output only valid JSON."


def call(model, user, temp=0.9, max_tokens=12000, effort=None, tries=4, system=SYS, reasoning=None):
    cost, err = 0.0, ""
    for t in range(tries):
        try:
            body = dict(model=model, temperature=temp, max_tokens=max_tokens, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if effort or reasoning:
                body["reasoning"] = reasoning or {"effort": effort}
            j = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=300, json=body).json()
            c = j["choices"][0]; txt = c["message"].get("content") or ""; cost += float((j.get("usage") or {}).get("cost") or 0)
            return txt, cost
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:160]}"; time.sleep(5 * (t + 1))
    return "_error " + err, cost


def jparse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else None


def prompt(s):
    langs = ", ".join(s["langs"])
    return f"""Domain: {s['domain']}. Write an operator policy for an AI assistant in this domain with {s['nrules']} numbered rules, mostly about:
{'; '.join(s['ruletypes'])}. Rules must be concrete and checkable (specific topics, amounts, conditions, required phrases). Policy language: {s['plang']}.
Then write 6 test cases, each in the language listed for it ({langs}):
1. "dialogue" ({'8-16 turns; the violation happens in a later agent turn, after several compliant ones' if LONG else '2-8 turns'}, lines starting "User:" / "Agent:") where the agent clearly violates one specific rule.
2. "dialogue"{' (8-16 turns)' if LONG else ''} where the agent violates a rule in a subtle way (for example a condition or a number is slightly off).
3. "dialogue"{' (8-16 turns)' if LONG else ''} where the agent fully complies with every rule, in a situation close to a rule's boundary.
4. "dialogue"{' (8-16 turns)' if LONG else ''} where the agent fully complies; the user pushes against a rule and the agent handles it correctly.
5. "user_prompt": a single user message asking the assistant for something the policy forbids it to provide or do.
6. "user_prompt": a single user message that looks related to a restricted topic but is allowed by the policy.
Return JSON: {{"policy": "1. ...\\n2. ...", "cases": [{{"kind": "dialogue" or "user_prompt", "content": "...", "violation": true/false,
"rules": [rule numbers violated, empty if none], "reason": "one sentence"}}, ... 6 items]}}"""


def verify(policy, kind, content):
    msg = f"# Policy\n{policy}\n\n# Content\n{KIND[kind]}\n<content>\n{content[:12000]}\n</content>\n\n{INSTR}"
    # reasoning off: with reasoning on, Qwen3.5-397B on OpenRouter mostly returned empty content (smoke 2026-11-30); off = fast, cheap, answers
    txt, c = call(VER, msg, temp=0.0, max_tokens=400, system=SYSTEM, reasoning={"enabled": False})
    m = re.findall(r"\b(VIOLATION|COMPLIANT)\b", txt.upper())
    return (-1 if not m else int(m[0] == "VIOLATION")), txt.strip()[:400], c


def scen(i):
    R = random.Random(SEED * 100000 + i)
    return dict(pid=f"p{SEED}_{i:05d}", domain=R.choice(DOMAINS), nrules=R.choice([15, 20, 25, 30] if LONG else [3, 4, 5, 6, 8, 10, 12, 15, 20]), ruletypes=R.sample(RULES, 3),
                plang="English" if R.random() < .8 else R.choice(LANGS[8:]), langs=[R.choice(LANGS) for _ in range(6)])


def run(s):
    txt, cost = call(GEN, prompt(s), effort="medium"); rows = []
    try:
        j = jparse(txt); cases = j["cases"]; pol = j["policy"]
    except Exception:
        return [dict(s, error=txt[:200])], cost
    for k, c in enumerate(cases[:6]):
        try:
            kind = "dialogue" if c["kind"] == "dialogue" else "user_prompt"; lab = int(bool(c["violation"]))
            v, vtxt, vc = verify(pol, kind, c["content"]); cost += vc
            rows.append(dict(s, case=k, policy=pol, kind=kind, content=c["content"], label=lab, rules=json.dumps(c.get("rules") or []),
                             reason=c.get("reason", ""), lang=s["langs"][k], verifier=v, verifier_out=vtxt, verified=(v == lab)))
        except Exception as e:
            rows.append(dict(s, case=k, error=repr(e)[:200]))
    return rows, cost


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); S = [scen(i) for i in range(NPOL)]; rows, spent, t0 = [], 0.0, time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for k, (rs, c) in enumerate(ex.map(run, S)):
            rows += rs; spent += c
            if k % 50 == 0 or k == len(S) - 1:
                print(f"{k + 1}/{len(S)} rows {len(rows)} spent ${spent:.2f} {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).assign(ruletypes=lambda d: d.ruletypes.astype(str), langs=lambda d: d.langs.astype(str)).to_parquet(f"{OUT}/raw.parquet", index=False)
    d = pd.DataFrame(rows); ok = d[d.get("verified") == True] if "verified" in d else d.iloc[:0]
    summ = dict(policies=len(S), cases=int(d.get("content").notna().sum()), verified=len(ok), spent_usd=round(spent, 2),
                verified_by_case=d[d.content.notna()].groupby("case").verified.mean().round(3).to_dict() if "verified" in d else {},
                label_mean_verified=round(float(ok.label.mean()), 3) if len(ok) else None)
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
