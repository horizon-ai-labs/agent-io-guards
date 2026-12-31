# is a submitted model fine-tuned from another submission rather than from the shared base? compares weight deltas from the base model
import sys, torch
from transformers import AutoModelForSequenceClassification as C, AutoModel
base, *ms = sys.argv[1:]
b = AutoModel.from_pretrained(base, dtype=torch.float32).state_dict()
D = {}
for m in ms:
    M = C.from_pretrained(m, dtype=torch.float32); s = getattr(M, M.base_model_prefix).state_dict()
    D[m] = {k: (s[k] - b[k]).flatten() for k in b if k in s and s[k].shape == b[k].shape and b[k].is_floating_point()}
    print(m, len(D[m]), "delta norm", round(sum(float(v.norm()) ** 2 for v in D[m].values()) ** .5, 3))
for i, x in enumerate(ms):
    for y in ms[i + 1:]:
        ks = [k for k in D[x] if k in D[y]]
        dot = sum(float(D[x][k] @ D[y][k]) for k in ks); n = lambda z: sum(float(D[z][k].norm()) ** 2 for k in ks) ** .5
        print(f"cos(delta) {x} ~ {y}: {dot / (n(x) * n(y) + 1e-12):.3f}")
