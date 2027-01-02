"""Plain average of the weights of several runs with the same start.  python zeroshot/average.py OUT MODEL_DIR MODEL_DIR ..."""
import os, shutil, sys
from safetensors.torch import load_file, save_file
out, dirs = sys.argv[1], sys.argv[2:]; os.makedirs(out, exist_ok=True); S = [load_file(f"{d}/model.safetensors") for d in dirs]
assert all(s.keys() == S[0].keys() for s in S)
save_file({k: (sum(s[k].double() for s in S) / len(S)).to(v.dtype) if v.is_floating_point() else v for k, v in S[0].items()}, f"{out}/model.safetensors", metadata={"format": "pt"})
for f in os.listdir(dirs[0]):
    if f.endswith(".json") and f != "train_log.json": shutil.copy(f"{dirs[0]}/{f}", out)
