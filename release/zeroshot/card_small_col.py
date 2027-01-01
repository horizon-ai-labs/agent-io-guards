"""Puts the v2.0 figures of multilingual-zeroshot-small into the tables of the base and large cards.  python release/zeroshot/card_small_col.py SIZE LIVE.md OUT.md"""
import json, sys
import numpy as np
from zs_tables import LANG, line, value
size, live, out = sys.argv[1:4]; me, old = (json.load(open(f"release/evals/zs_small{v}.json")) for v in ("", "_v1.3")); new, on, n = [], False, 0
for l in open(live).read().split("\n"):
    c = [x.strip() for x in l.strip("| ").split("|")] if l.startswith("|") else None
    if c is None: on = False
    elif "| small (141M) |" in l and "**this model**" in l: on = True; l = l.replace("| small (141M) |", "| small v2.0 (141M) |")
    elif on and not l.startswith("|---"): assert c[2].strip("*") == f"{value(old, c[0]):.3f}", l; l = line(c[0], [c[1], f"{value(me, c[0]):.3f}"] + c[3:]); n += 1
    elif l.startswith("| small (141M) |"): en = [np.mean([me[d][x]["acc"] for x in LANG.values() if x != "en"]) for d in ("massive", "sib200")]; m = me["native_labels"]; l = f"| small v2.0 (141M) | {m['massive']:.3f} | {en[0]:.3f} | {m['sib200']:.3f} | {en[1]:.3f} |"; n += 1
    new.append(l)
t = "\n".join(new); a = "### Multilingual\n"; assert t.count(a) == 1 and n > 25, n
note = {"base": "On fine-grained intents it is close to this model at less than half the size (better on MTOP, Banking77 and CLINC150, lower on MASSIVE); this model is better on topics, emotions and most languages.",
        "large": "On fine-grained intents it is close to this model at a quarter of the size (better on MTOP and CLINC150, lower on MASSIVE); this model is better on topics, emotions and low-resource languages."}[size]
t = t.replace(a, f"**January 2027:** the small model has a new version, [v2.0](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-small), trained on whole label sets. {note}\nIts card also compares all three sizes on eight further test sets. The same training did not meet our limits for this size, so this model is unchanged.\n\n".replace("did not meet our limits for this size", "did not meet our limits for this size" if size == "base" else "did not meet our limits on the base size and was not taken further for this one") + a)
open(out, "w").write(t); print(size, n, "rows")
