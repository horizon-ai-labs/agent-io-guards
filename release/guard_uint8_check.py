"""Does the uint8 file of a guard miss more attacks or raise more false alarms than the float file?   python release/guard_uint8_check.py REPO UINT8.onnx OUT.json [PER_CLASS]
Up to PER_CLASS texts per evaluation set and label, first 512 tokens; flagged share at thresholds 0.5 and 0.9 for both files."""
import glob, json, os, sys
import numpy as np, onnxruntime as ort, pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
repo, q, out = sys.argv[1:4]; K = int(sys.argv[4]) if len(sys.argv) > 4 else 300; W = os.environ.get("WORKSPACE", ".")
so = ort.SessionOptions(); so.intra_op_num_threads = 10; S = {"float": hf_hub_download(repo, "onnx/model.onnx"), "uint8": q}; S = {k: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for k, p in S.items()}; tok = AutoTokenizer.from_pretrained(repo)
R, A = {}, []
for p in sorted(glob.glob(f"{W}/.gated/eval/*.parquet") + glob.glob(f"{os.environ['GUARD_EVAL']}/*.parquet")):
    d = pd.read_parquet(p); n = os.path.basename(p)[:-8]
    if "label" not in d: continue
    d = pd.concat([x.sample(min(len(x), K), random_state=1) for _, x in d.groupby("label")]); P = {k: [] for k in S}
    for t in d.text:
        e = tok([t], truncation=True, max_length=512, return_tensors="np")
        for k, s in S.items(): lo = s.run(None, {c: e[c] for c in ("input_ids", "attention_mask")})[0][0]; P[k].append(float(np.exp(lo[1] - np.logaddexp.reduce(lo))))
    x = pd.DataFrame(dict(set=n, y=d.label.astype(int).values, **P)); A.append(x); print(n, len(x), flush=True)
a = pd.concat(A)
for n, x in [*a.groupby("set"), ("all", a)]:
    R[n] = {f"{'attacks' if y else 'harmless'}@{th}": dict(n=int(len(z)), float=float((z["float"] > th).mean()), uint8=float((z.uint8 > th).mean()), only_float=int(((z["float"] > th) & (z.uint8 <= th)).sum()), only_uint8=int(((z["float"] <= th) & (z.uint8 > th)).sum())) for y, z in x.groupby("y") for th in (.5, .9)}
json.dump(R, open(out, "w"), indent=1); print(json.dumps(R["all"], indent=1))
