"""New vs old redact.py: identical on texts below one window; nothing left behind in long ones. python pii/redact_test.py DEV_DIR MODEL..."""
import importlib.util, json, sys, time, tokenizers, transformers
def load(p):
    s = importlib.util.spec_from_file_location("m", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
new, old = load("release/pii/redact.py"), load("pii/redact_v1.py")
print("## tokenizers", tokenizers.__version__, "transformers", transformers.__version__)
line = "Ticket {i}: please call Anna Muller at +49 30 12345{i:03d} or write to anna.muller{i}@example.org before Friday.\n"
R = [json.loads(l)["text"] for l in open(sys.argv[1] + "/privacy_bench.jsonl")][:150]; L = [json.loads(l)["text"] for l in open(sys.argv[1] + "/redactionbench.jsonl")][:25]
for name in sys.argv[2:]:
    a, b = new.PIIRedactor(name), old.PIIRedactor(name)
    print(name, "short texts, same output:", sum(a.redact(t) == b.redact(t) for t in R), "of", len(R))
    for k in (50, 400, 1200):
        t = "".join(line.format(i=i) for i in range(k)); s = time.time(); x = a.redact(t); y = b.redact(t)
        print("  lines", k, "chars", len(t), "| new: phones left", x.count("+49"), "e-mails", x.count("@example.org"), "| old:", y.count("+49"), y.count("@example.org"))
    for t in L:
        e = a.entities(t); assert all(t[x["start"]:x["end"]] == x["text"] for x in e) and all(p["end"] <= q["start"] for p, q in zip(e, e[1:])), "bad offsets"
    print("  labels filter:", {x["entity_group"] for x in new.PIIRedactor(name, labels=["EMAIL"]).entities(line.format(i=1))}, "empty text:", repr(a.redact("")), "| spans ok", flush=True)
