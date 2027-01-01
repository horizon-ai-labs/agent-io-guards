"""Weight interpolation between the released model and a model fine-tuned from it: w = (1 - a) * old + a * new, for every tensor.   python zeroshot/interpolate.py OLD NEW ALPHA OUT"""
import os, shutil, sys
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
old, new, a, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True)
d = old if os.path.isdir(old) else snapshot_download(old, allow_patterns=["model.safetensors", "config.json"]); A, B = load_file(f"{d}/model.safetensors"), load_file(f"{new}/model.safetensors"); assert A.keys() == B.keys(), set(A) ^ set(B)
save_file({k: ((1 - a) * A[k].float() + a * B[k].float()).to(B[k].dtype) for k in B}, f"{out}/model.safetensors", metadata={"format": "pt"})
for f in ("config.json", "tokenizer.json", "tokenizer_config.json"): shutil.copy(f"{new}/{f}", f"{out}/{f}")
print("interpolated", old, new, a, "max weight change", max(float((A[k].float() - B[k].float()).abs().max()) for k in B), flush=True)
