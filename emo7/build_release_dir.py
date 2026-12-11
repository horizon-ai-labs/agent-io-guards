"""Emotion (j-hartmann labels) release dir: weights + base tokenizer_config (transformers-4.x compatible).  python emo7/build_release_dir.py SRC BASE OUT"""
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
for t in ["I can't believe they cancelled the show, I'm so upset right now.", "Wow, I did not see that coming at all!",
          "Ich habe Angst vor der Operation morgen.", "¡Qué alegría verte de nuevo, amigo!", "这家餐厅的卫生条件太恶心了。", "The meeting is at 3 pm in room 204."]:
    r = clf(t); r = r[0] if r and isinstance(r[0], list) else r
    print({d["label"]: round(d["score"], 3) for d in r}, "|", t[:70], flush=True)
