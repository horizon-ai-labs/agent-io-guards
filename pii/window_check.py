"""Does the token-classification pipeline cover a whole long document? Checks tokenizer overflow, chunk count and reach of the predictions."""
import sys, torch, transformers
from transformers import AutoTokenizer, pipeline
sys.path.insert(0, "release/pii")
print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
line = "Ticket {i}: please call Anna Muller at +49 30 12345{i:03d} or write to anna.muller{i}@example.org before Friday.\n"
doc = lambda n: "".join(line.format(i=i) for i in range(n))
for name in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(name)
    print("==", name, type(tok).__name__, "fast", tok.is_fast, "mml", tok.model_max_length, "backend truncation", tok.backend_tokenizer.truncation if hasattr(tok, "backend_tokenizer") else None)
    t = doc(400); n = len(tok(t, truncation=False)["input_ids"]); print("chars", len(t), "tokens", n)
    for kw in (dict(max_length=2048), dict()):
        for pad in (True, False):
            e = tok(t, truncation=True, return_overflowing_tokens=True, stride=128, padding=pad, return_offsets_mapping=True, **kw)
            ids = e["input_ids"]; many = isinstance(ids[0], list)
            print("tok", kw, "pad", pad, "chunks", len(ids) if many else "FLAT", [len(x) for x in ids][:4] if many else len(ids), "last offset", max(b for o in (e["offset_mapping"] if many else [e["offset_mapping"]]) for a, b in o))
    for mml in (tok.model_max_length, 2048):
        for when in ("before", "after"):
            tk = AutoTokenizer.from_pretrained(name)
            if when == "before": tk.model_max_length = mml
            p = pipeline("token-classification", model=name, tokenizer=tk, aggregation_strategy="simple", stride=128)
            if when == "after": p.tokenizer.model_max_length = mml
            ch = list(p.preprocess(t, **{**p._preprocess_params, **p._sanitize_parameters()[0]}))
            for call in (1, 2):
                r = p(t); print("pipe mml", mml, "set", when, "call", call, "chunks", len(ch), "ents", len(r), "max end", max([int(x["end"]) for x in r] or [0]), "of", len(t), flush=True)
    from redact import PIIRedactor
    r = PIIRedactor(name)
    for k in (50, 400, 1200):
        t = doc(k); red = r.redact(t); print("redact.py lines", k, "chars", len(t), "phones left", red.count("+49"), "e-mails left", red.count("@example.org"), flush=True)
