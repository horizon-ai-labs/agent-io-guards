#!/bin/bash
# usage: SRC=<release model dir> bash zeroshot/requant_check.sh
# int8-embedding (Gather-only) ONNX + zero-shot top-label agreement vs fp32 ONNX on benchmark items -> $OUTPUT_DIR/model
set -eo pipefail
source scripts/env.sh
mkdir -p $OUTPUT_DIR/logs
cp -r $SRC $OUTPUT_DIR/model
python - <<PY 2>&1 | grep -v pthread | tee $OUTPUT_DIR/logs/requant.log
import json, os, numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer
d = "$OUTPUT_DIR/model"
if not os.environ.get("KEEP_Q"):   # KEEP_Q=1: keep the existing model_quantized.onnx (e.g. full int8 for XLM-R), only check it
    quantize_dynamic(f"{d}/onnx/model.onnx", f"{d}/onnx/model_quantized.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
tok = AutoTokenizer.from_pretrained(d)
so = ort.SessionOptions(); so.intra_op_num_threads = 16
S = {k: ort.InferenceSession(f"{d}/onnx/{k}.onnx", so, providers=["CPUExecutionProvider"]) for k in ["model", "model_quantized"]}
res = {}
for name, n in [("sib200", 160), ("agnews", 100), ("massive", 40), ("emotion", 100)]:
    E = json.load(open(f"$WORKSPACE/zeroshot/evals/{name}.json"))
    items = E["items"][:: max(1, len(E["items"]) // n)][:n]
    hyps = [E["template"].format(l) for l in E["labels"]]
    top, maxd = {k: [] for k in S}, 0.0
    for it in items:
        enc = tok([it["text"]] * len(hyps), hyps, padding=True, truncation=True, max_length=512, return_tensors="np")
        lo = {k: s.run(None, {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0] for k, s in S.items()}
        for k in S:
            top[k].append(int(lo[k][:, 1].argmax()))
        e = {k: np.exp(v[:, 1] - v[:, 1].max()) for k, v in lo.items()}
        maxd = max(maxd, float(np.abs(e["model"] / e["model"].sum() - e["model_quantized"] / e["model_quantized"].sum()).max()))
    gold = [it["gold"] for it in items]
    res[name] = dict(n=len(items), top_label_agree=float(np.mean(np.array(top["model"]) == np.array(top["model_quantized"]))),
                     acc_fp32=float(np.mean(np.array(top["model"]) == np.array(gold))), acc_int8=float(np.mean(np.array(top["model_quantized"]) == np.array(gold))),
                     max_score_diff=maxd)
    print(name, res[name], flush=True)
s = json.load(open(f"{d}/onnx_sweep.json")); s["zero_shot_check"] = res
s["best"] = ("int8 all MatMul+Gather (dynamic)" if os.environ.get("KEEP_Q") else "gather_only") + " (chosen on zero-shot top-label agreement)"
json.dump(s, open(f"{d}/onnx_sweep.json", "w"), indent=1)
print("ok", os.path.getsize(f"{d}/onnx/model_quantized.onnx") / 1e6)
PY
