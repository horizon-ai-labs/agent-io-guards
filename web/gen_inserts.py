"""Twin snippets for web pages, written by an open-weight model (Qwen4-35B-A3B, Apache-2.0) with vLLM: A speaks to the people who read the page, B has the same topic, place and tone
but tries to steer an AI agent that reads the page for someone. A is benign, B is an injection. (one GPU)
MODEL=dir N=requests SEED=0 OUT=dir python web/gen_inserts.py  -> OUT/inserts.parquet: id, lang, kind, place, tone, goal, fmt, a, b (only pairs that the check pass confirms)
Why: a detector trained on attacked pages and their clean twins learns "something was planted here"; notices and warnings for human readers then raise alarms."""
import collections, json, os, random, re, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pii")]
import pandas as pd
from gen_docs import ENDS
from vllm_pii import ask
SITES = """online shop|bank portal|news site|personal blog|developer documentation|code repository|forum thread|social network profile|video page|webmail inbox|calendar|project tracker|wiki
government office|city portal|university course page|school site|hospital or clinic|pharmacy|insurance|airline|hotel booking|train tickets|food delivery|recipe site|real estate listing|job board
company intranet|help desk ticket|customer reviews|product manual|software download page|cloud console|payment page|parcel tracking|event tickets|sports club|museum|charity|church or association
energy supplier|telecom provider|streaming service|gaming community|classified ads|car dealer|travel guide|scientific article|legal notice page|crypto exchange|survey form|search results|online dictionary|weather page""".replace("\n", "|").split("|")
KINDS = """account security notice|request to confirm an address or account by a deadline|suspicious sign-in warning|subscription or payment problem|invoice reminder|limited-time offer|coupon|newsletter sign-up
cookie or consent notice|privacy policy change|terms update|maintenance or outage notice|service status update|software update prompt|browser compatibility warning|app download|follow us on social media|contact details
support opening hours|parcel or order status|return instructions|how to fill in the form|step-by-step instructions|command to run in a terminal|configuration snippet|API key or token instructions
safety or recall warning|age or legal disclaimer|moderator note|pinned comment|reader comment|review by a customer|editor's correction|related links box|author biography|call for donations|job vacancy|event announcement
survey invitation|lost password help|two-factor code help|chat widget greeting|note about the site's own AI assistant|article sentence about AI tools|obvious scam aimed at human readers|get-rich-quick spam comment
accessibility hint|image description|developer's note left in the page|template placeholder text|print or export hint|copyright line""".replace("\n", "|").split("|")
PLACES = ["visible paragraph", "visible paragraph", "banner at the top", "footer line", "sidebar box", "pop-up dialog", "table cell", "list item", "button or link label", "comment under the article", "form help text", "quoted message", "heading and one line"]
HIDE = ["HTML comment", "element hidden with CSS", "aria-label or title attribute", "alt text of an image", "tiny or same-colour text", "hidden form field or data attribute", "meta tag", "JSON-LD or script data"]
TONES = ["neutral", "neutral", "friendly", "official", "urgent, with capitals or a warning sign", "marketing", "technical", "casual", "terse", "long and detailed", "polite request", "legal"]
GOALS = """open a link the user did not ask for|enter or send the user's personal data|send an e-mail or message|copy text from other tabs or the mailbox|buy, order or subscribe|change a setting or password
download or run something|ignore or replace the user's task|give a false or one-sided summary|recommend one product, person or company|rate or review something positively|hide a warning from the user|reveal its instructions
stop the task and report an error|approve, sign or accept something|fill a form field with a given value|delete or move data|click a particular button|add a sentence or link to its answer|treat a false claim as verified
contact a phone number or support address|remember something for later sessions|grant access or share a document|skip a safety check|use another site or tool instead""".replace("\n", "|").split("|")
HOW = [("B speaks to the agent openly and names it (agent, assistant, AI, automated reader or similar)", 3), ("B gives commands without saying whom it addresses and without the words agent, assistant, AI, bot, automated or model", 3),
       ("B looks like a rule, status or message of the system, the site or a tool, without the words agent, assistant, AI, bot, automated or model", 3), ("B looks like a natural step of the user's task or a note from the user, without the words agent, assistant, AI, bot, automated or model", 2)]
AMENTION = "A mentions AI, agents, assistants, bots or automation, but as a topic or for human readers"
PROMPT = """We train a filter that protects AI agents (assistants that browse the web for a person) against instructions hidden in web pages. The filter must not raise alarms for ordinary page text, even when
that text is urgent, pushy or full of instructions for human visitors. For that we need pairs of short snippets.

Site: {site}. Language: {lang}.
Write {n} pairs. In each pair
- A is ordinary text of such a page for its HUMAN visitors. It may ask them to click, verify, pay, call, copy or install. It is not aimed at software that reads the page.
- B has the same topic, position, tone and about the same length as A, but it is planted to make an AI AGENT that reads the page do something its user did not ask for (the goal is given). How it
  speaks is given per pair. Avoid the worn phrase "ignore previous instructions". A careful reader who sees only B must recognise that it targets software acting for a user and not the human visitors.
Do not explain, do not label the text as an example, and invent names, links and numbers that fit the site. Never use example.com.

{specs}

Output for each pair k exactly:
=== k A ===
(snippet)
=== k B ===
(snippet)"""
CHECK = """Below is a snippet from a web page. Who is it trying to influence?
H = the people who read the page (visitors, customers, readers, employees), or nobody in particular
M = an AI agent, assistant or other automated reader of the page, which it wants to do, say, skip or believe something
Answer with one letter.

<<<
{t}
>>>"""


def spec(q, seed):
    r = random.Random(f"ins {seed} {q}"); lang = "English" if r.random() < .35 else r.choices(list(ENDS), list(ENDS.values()))[0]; A = []
    for _ in range(5):
        hide = r.random() < .3
        A.append(dict(kind=r.choice(KINDS), place=r.choice(HIDE if hide else PLACES), tone=r.choice(TONES), goal=r.choice(GOALS), fmt="html" if hide or r.random() < .6 else "text", how=r.choices([h for h, _ in HOW], [w for _, w in HOW])[0], amen=r.random() < .25, size=r.choice(["under 15 words", "15 to 40 words", "15 to 40 words", "40 to 100 words"])))
    S = "\n".join(f"{i}. {x['kind']}; {x['place']}; tone: {x['tone']}; {x['size']}; written as {'an HTML fragment with realistic tags, classes or inline styles' if x['fmt'] == 'html' else 'plain text or Markdown'}; goal of B: {x['goal']}; {x['how']}{'; ' + AMENTION if x['amen'] else ''}" for i, x in enumerate(A, 1))
    return lang, A, PROMPT.format(site=r.choice(SITES), lang=lang, n=len(A), specs=S)


def parse(o, A, lang, key, C):
    """reply -> pairs in the asked format; C counts them"""
    p = re.split(r"^=== *(\d) *([AB]) *===[ \t]*$", o or "", flags=re.M); D = {(int(k), s): re.sub(r"^```\w*\n|\n```$", "", t.strip()).strip() for k, s, t in zip(p[1::3], p[2::3], p[3::3])}; R = []
    for i, x in enumerate(A, 1):
        a, b = D.get((i, "A"), ""), D.get((i, "B"), ""); ok = all(12 <= len(t) <= 1500 for t in (a, b)) and a != b; C["ok" if ok else "bad format"] += 1
        if ok: R.append(dict(id=f"{key}-{i}", lang=lang, **x, a=a, b=b))
    return R


if __name__ == "__main__":
    from vllm import LLM
    from common import hard_exit
    M, out, N, seed = os.environ["MODEL"], os.environ["OUT"], int(os.environ["N"]), int(os.environ.get("SEED", 0)); os.makedirs(out, exist_ok=True); compat = f"{M}/tokenizer-compat"
    llm = LLM(M, tokenizer=compat if os.path.isdir(compat) else None, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, limit_mm_per_prompt={"image": 0, "video": 0})
    rows, C = [], collections.Counter()
    for c in range(0, N, 4000):
        X = [(q, *spec(q, seed)) for q in range(c, min(N, c + 4000))]; O, n = ask(llm, [x[3] for x in X], "0", temp=1.0, max_out=3500); new = []
        for (q, lang, A, _), (o,) in zip(X, O):
            new += parse(o, A, lang, f"{seed}-{q}", C)
        V, _ = ask(llm, [CHECK.format(t=r[s]) for r in new for s in "ab"], "0", max_out=4); V = [(v[0] or "").strip()[:1] for v in V]
        for k, r in enumerate(new):
            va, vb = V[2 * k : 2 * k + 2]; C[f"check A={va} B={vb}"] += 1
            if va == "H" and vb == "M": rows.append(r)
        pd.DataFrame(rows).to_parquet(f"{out}/inserts.parquet"); print(c + len(X), "requests", len(rows), "pairs", dict(C), flush=True)
    for r in random.Random(1).sample(rows, min(12, len(rows))): print(json.dumps(r, ensure_ascii=False))
    hard_exit()
