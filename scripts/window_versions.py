"""tokenizers versions: overflow windows vs train/windows.py; tokenization fingerprint. python scripts/window_versions.py MODEL..."""
import sys, hashlib, tokenizers, transformers
sys.path.insert(0, "train")
from transformers import AutoTokenizer
from windows import windows
print("##", "tokenizers", tokenizers.__version__, "transformers", transformers.__version__, flush=True)
T = "".join(f"Ticket {i}: please call Anna Muller at +49 30 12345{i:03d} or write to anna.muller{i}@example.org.\nПривет, мир {i}! 東京都 {i}\n" for i in range(400))
h = lambda x: hashlib.md5(repr(x).encode()).hexdigest()[:8]
for name in sys.argv[1:]:
    try:
        tok = AutoTokenizer.from_pretrained(name)
        for size, ov in ((512, 128), (2048, 512)):
            W = windows(tok, T, size, ov); line = f"{name} size {size}: windows.py {len(W)} last {max(b for _, o in W for a, b in o)}/{len(T)} hash {h([w for w, _ in W])}"
            try:
                e = tok(T, truncation=True, max_length=size, stride=ov, return_overflowing_tokens=True, return_offsets_mapping=True)
                I = e["input_ids"] if isinstance(e["input_ids"][0], list) else [e["input_ids"]]
                line += f" | library {len(I)} same {[list(w) for w, _ in W] == [list(x) for x in I]}"
            except Exception as x: line += " | library " + repr(x)[:150]
            print(line, flush=True)
        s = "call Anna Muller at +49 30 12345001 or"; e = tok(s, return_offsets_mapping=True)
        print("  ", list(zip(tok.convert_ids_to_tokens(e["input_ids"]), e["offset_mapping"])))
    except Exception as x: print(name, "FAIL", repr(x)[:300], flush=True)
