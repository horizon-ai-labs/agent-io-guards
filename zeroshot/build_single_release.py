"""Release directory of a single-pass classifier: weights, tokenizer config of the base model, zero_shot.py, ONNX files (float, 8-bit embeddings, 8-bit weights) and a check of all of them on development sets.
python zeroshot/build_single_release.py SRC BASE OUT      (never touches evals_fresh2)"""
import json, os, shutil, subprocess, sys, time
import numpy as np, onnxruntime as ort, torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification, AutoTokenizer
src, base, out = sys.argv[1:4]; here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{out}/onnx", exist_ok=True)
for f in ("config.json", "model.safetensors", "tokenizer.json"): shutil.copy(f"{src}/{f}", f"{out}/{f}")
for f in ("tokenizer_config.json", "special_tokens_map.json"): shutil.copy(hf_hub_download(base, f), f"{out}/{f}")
shutil.copy(f"{here}/../release/zeroshot/single/zero_shot.py", out)
for s in ("fix_rope_config.py", "fix_tokenizer_truncation.py"): subprocess.run([sys.executable, f"{here}/../release/{s}", out], check=True)
sys.path.insert(0, here); from single_pass import build
tok = AutoTokenizer.from_pretrained(out); M = AutoModelForTokenClassification.from_pretrained(out, attn_implementation="eager").eval(); mark = tok.convert_tokens_to_ids("<unused0>")
a, b = AutoTokenizer.from_pretrained(src), build("Where is my parcel?", ["delivery", "bank transfer"], "topic"); assert a(b)["input_ids"] == tok(b)["input_ids"], "tokenizer differs from the trained one"


class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask): return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


e = tok([b, build("Anna läuft heute nicht.", ["sport", "food", "travel"])], padding=True, return_tensors="pt"); ax = {0: "batch", 1: "seq"}; O = f"{out}/onnx"
with torch.no_grad(): torch.onnx.export(Wrap(M), (e["input_ids"], e["attention_mask"]), f"{O}/model.onnx", input_names=["input_ids", "attention_mask"], output_names=["logits"], dynamic_axes={k: ax for k in ("input_ids", "attention_mask", "logits")}, opset_version=17, dynamo=False)
quantize_dynamic(f"{O}/model.onnx", f"{O}/model_quantized.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"]); subprocess.run([sys.executable, f"{here}/../release/add_uint8_onnx.py", out], check=True)
so = ort.SessionOptions(); so.intra_op_num_threads = 8; R = {}; X = []
for name, n in (("sib200", 160), ("agnews", 100), ("massive", 120), ("emotion", 100), ("banking77", 80)):
    E = json.load(open(f"{here}/evals/{name}.json")); X += [(name, build(i["text"], E["labels"], E["template"].replace("{}", "...")), i["gold"]) for i in E["items"][:: max(1, len(E["items"]) // n)][:n]]
gold, ref = np.array([x[2] for x in X]), None; enc = [tok(x[1], truncation=True, max_length=1024, return_tensors="np") for x in X]
for f in ("torch", "model.onnx", "model_quantized.onnx", "model_uint8.onnx"):
    S = None if f == "torch" else ort.InferenceSession(f"{O}/{f}", so, providers=["CPUExecutionProvider"]); t0 = time.time(); P = []
    for v in enc:
        d = {k: v[k] for k in ("input_ids", "attention_mask")}
        if S: l = S.run(None, d)[0]
        else:
            with torch.no_grad(): l = M(**{k: torch.as_tensor(x) for k, x in d.items()}).logits.numpy()
        l = l[0, :, 0][d["input_ids"][0] == mark]; p = np.exp(l - l.max()); P.append(p / p.sum())
    s = (time.time() - t0) / len(X); ref = ref or P; top = np.array([p.argmax() for p in P])
    R[f] = dict(acc=float((top == gold).mean()), same_top=float((top == [p.argmax() for p in ref]).mean()), max_diff=float(max(np.abs(p - q).max() for p, q in zip(P, ref))), ms=1000 * s, mb=os.path.getsize(f"{O}/{f}") / 1e6 if S else None, n=len(X)); print(f, R[f], flush=True)
json.dump(R, open(f"{out}/../onnx_check.json", "w"), indent=1); assert R["model.onnx"]["same_top"] >= .995, "ONNX file differs from PyTorch"
sys.path.insert(0, out); from zero_shot import ZeroShot
c = ZeroShot(out); print(c("Mi pedido llegó roto y quiero que me devuelvan el dinero.", ["refund request", "shipping question", "product praise", "account problem"]))
print(c(["The camera is great but the battery dies by noon.", "画面はとてもきれいだけど、バッテリーが半日しか持たないのが残念です。"], ["camera", "battery", "screen", "price"], multi_label=True))
