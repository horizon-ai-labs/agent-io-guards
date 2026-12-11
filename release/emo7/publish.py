"""python release/emo7/publish.py SIZE RELEASE_DIR "msg"   -> Horizon-Labs/multilingual-basic-emotions-SIZE (+ tag v1.0 if new)"""
import json, os, sys
from huggingface_hub import HfApi, CommitOperationAdd
size, d, msg = sys.argv[1:4]
repo = f"Horizon-Labs/multilingual-basic-emotions-{size}"
api = HfApi(); new = not api.repo_exists(repo); api.create_repo(repo, exist_ok=True)
ops = [CommitOperationAdd(f, f"{d}/{f}") for f in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]]
ops += [CommitOperationAdd(f"onnx/{f}", f"{d}/onnx/{f}") for f in ["model.onnx", "model_quantized.onnx"] if os.path.exists(f"{d}/onnx/{f}")]
ops.append(CommitOperationAdd("onnx/quantization_check.json", f"{d}/onnx_sweep.json"))
ops.append(CommitOperationAdd("training/val_metrics.json", f"{d}/val_metrics.json"))
t = json.load(open(f"{d}/train_log.json")); t["args"]["data"] = "see code/"; t["args"]["out"] = "model"
ops.append(CommitOperationAdd("training/train_log.json", json.dumps(t, indent=1).encode()))
ops.append(CommitOperationAdd("training/data_stats.json", "release/evals/emo7_data_stats.json"))
ops.append(CommitOperationAdd("README.md", f"release/emo7/README_{size}.md"))
for a, b in [("eval/this_model.json", f"emo7_{size}.json"), ("eval/seeds.json", "emo7_seeds.json"), ("eval/baselines.json", "emo7_baselines.json")]:
    ops.append(CommitOperationAdd(a, f"release/evals/{b}"))
for p in ["emo7/build_evals.py", "emo7/eval_emo7.py", "emo7/teacher_emo7.py", "emo7/mine_emo.py", "emo7/build_data.py", "emo7/run_train.sh",
          "sentiment/train_sent.py", "scripts/decontam.py", "train/export_onnx.py", "train/quant_sweep.py"]:
    ops.append(CommitOperationAdd(f"code/{p}", p))
pats = [x for x in [os.environ.get("HF_TOKEN", ""), os.environ.get("GH_TOKEN", "")] if x]
for o in ops:
    b = o.path_or_fileobj if isinstance(o.path_or_fileobj, bytes) else (open(o.path_or_fileobj, "rb").read() if os.path.getsize(o.path_or_fileobj) < 5e6 else b"")
    assert not any(x.encode() in b for x in pats), o.path_in_repo
    assert b"/fast/" not in b, o.path_in_repo  # no cluster paths in published files
oid = api.create_commit(repo, operations=ops, commit_message=msg).oid; print(repo, oid)
if new:
    api.create_tag(repo, tag="v1.0", revision=oid); print("tagged v1.0")
