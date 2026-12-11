"""Star-rating release dir: weights + base tokenizer_config (transformers-4.x compatible).  python stars/build_release_dir.py SRC BASE OUT"""
import os, shutil, sys
from huggingface_hub import hf_hub_download
src, base, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for f in ["config.json", "model.safetensors", "tokenizer.json", "train_log.json", "val_metrics.json"]:
    if os.path.exists(f"{src}/{f}"):
        shutil.copy(f"{src}/{f}", f"{out}/{f}")
for f in ["tokenizer_config.json", "special_tokens_map.json"]:
    shutil.copy(hf_hub_download(base, f), f"{out}/{f}")
from transformers import pipeline
clf = pipeline("text-classification", model=out, device=0, top_k=None)
for t in ["Absolutely love it. Arrived quickly, works perfectly, worth every penny.", "It does the job, but the battery barely lasts a day.",
          "Kaputt nach zwei Wochen, der Kundendienst antwortet nicht. Nie wieder.", "El hotel estaba limpio y el personal fue amable, aunque el desayuno era flojo.",
          "思っていたより小さかったですが、品質は良いです。", "Totalna porażka, nie polecam nikomu."]:
    r = clf(t); r = r[0] if r and isinstance(r[0], list) else r
    print({d["label"]: round(d["score"], 3) for d in r}, "|", t[:70], flush=True)
