"""PIIMark v1 test split (CC-BY-NC, evaluation only, report only), scored with the benchmark's own score.py: python pii/eval_piimark.py --models a,b --out piimark.json
Every model with its default labels and argmax decisions; texts over 4,000 characters go through overlapping windows."""
import argparse, collections, importlib.util, json, os, sys
import torch
from huggingface_hub import hf_hub_download as hd
from transformers import AutoTokenizer, pipeline
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from windows import windows
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
K = dict(repo_type="dataset", revision="c88115b6a9f35f6289dfe9071f9507d2c5955b4f"); sp = importlib.util.spec_from_file_location("score", hd("openanonymizer/piimark", "score.py", **K)); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
items = S.load(hd("openanonymizer/piimark", "data/test.jsonl", **K)); items = items[: a.limit] if a.limit else items; print(len(items), "items", sum(len(x["text"]) > 4000 for x in items), "long", flush=True); R = {}
for name in a.models.split(","):
    tok = AutoTokenizer.from_pretrained(name); size = min(tok.model_max_length, 2048) if tok.model_max_length < 100000 else 512
    nlp = pipeline("token-classification", model=name, tokenizer=tok, aggregation_strategy="simple", device=0, dtype=torch.bfloat16); P = collections.defaultdict(list)
    lim = 4000 if size > 512 else 0; J = []   # models with 512 positions: always windows
    for x in items:
        if len(x["text"]) <= lim: J.append((x["id"], 0, x["text"]))
        else:
            for _, o in windows(tok, x["text"], size - 8, min(128, size // 4)):
                o = [z for z in o if z[1] > z[0]]
                if o: J.append((x["id"], o[0][0], x["text"][o[0][0] : o[-1][1]]))
    J.sort(key=lambda j: len(j[2]))
    for (i, s, _), E in zip(J, nlp((j[2] for j in J), batch_size=64)):
        P[i] += [[int(e["start"]) + s, int(e["end"]) + s, e["entity_group"]] for e in E if e.get("start") is not None and str(e["entity_group"]).upper() not in ("O", "")]
    st, al = (S.summarise(*S.score(items, P, ex), by=["lang", "slice"]) for ex in ({"NAME", "QUASI", "SPECIAL"}, set())); R[name] = dict(structured=st, all=al)
    print(name, "structured recall", st["all"]["entity_recall"], "harmless masked", al["all"]["harmless_masked"], "all categories", al["all"]["entity_recall"], flush=True); json.dump(R, open(a.out, "w"), indent=1); del nlp; torch.cuda.empty_cache()
