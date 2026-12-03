"""Publish prompt-injection-guard-base v2.3: release dir fc17bf0b + card (.tmp/inj_base_v23.md from release/card_v23_base.py) + as-shipped
eval + tool-output / claim / overlap / third-party results + code, then tag v2.3.   python release/publish_v23_base.py [--dry]"""
import glob, json, os, sys
from huggingface_hub import HfApi, CommitOperationAdd

REPO, J = "Horizon-Labs/prompt-injection-guard-base", glob.glob("/outputs/fc17bf0b-*")[0]; D = f"{J}/model"
clean = lambda o: json.loads(json.dumps(o).replace(J, "").replace(os.path.dirname(J), ""))
ev = json.load(open(f"{J}/eval_results.json")); ev = {"Horizon-Labs/prompt-injection-guard-base (v2.3)": list(ev.values())[0]}
for v in ev.values():
    v.pop("_meta", None)
ops = [CommitOperationAdd(f, f"{D}/{f}") for f in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]]
ops += [CommitOperationAdd(f"onnx/{f}", f"{D}/onnx/{f}") for f in sorted(os.listdir(f"{D}/onnx"))]
ops.append(CommitOperationAdd("onnx/quantization_check.json", f"{D}/onnx_sweep.json"))
ops.append(CommitOperationAdd("training/val_metrics.json", f"{D}/val_metrics.json"))
t = json.load(open(f"{D}/train_log.json")); t["args"]["data"] = "see code/ (inj/build_v27.py; small v2.7 training data)"; t["args"]["out"] = "model"
ops.append(CommitOperationAdd("training/train_log.json", json.dumps(t, indent=1).encode()))
ops.append(CommitOperationAdd("README.md", ".tmp/inj_base_v23.md"))
ops.append(CommitOperationAdd("eval/eval_results.json", json.dumps(clean(ev), indent=1).encode()))
sys.path.insert(0, "inj"); from tool_metrics import metrics
ops.append(CommitOperationAdd("eval/tool_outputs.json", json.dumps(metrics(glob.glob(f"{J}/preds/*")[0]), indent=1).encode()))
ops.append(CommitOperationAdd("eval/claim_set_nov2026.json", "release/evals/inj_claim_base_v23.json"))
ops.append(CommitOperationAdd("eval/overlap_audit.json", "release/evals/inj_contam_base_v23.json"))
X = glob.glob("/outputs/2b432890-*")[0]
ops.append(CommitOperationAdd("eval/benign_multilingual_fpr.json", json.dumps(clean(list(json.load(open(f"{X}/benign/fpr.json")).values())[0]), indent=1).encode()))
for p in ["train/train.py", "train/evaluate.py", "train/normalizer.py", "train/export_onnx.py", "train/quant_sweep.py", "release/build_release_dir.py",
          "inj/teacher_inj.py", "inj/build_v22.py", "inj/gen_hijack3.py", "inj/gen_benign_cmd.py", "inj/build_v23.py", "inj/build_v24_v25.py",
          "inj/gen_terse.py", "inj/build_v26.py", "inj/build_tool_evals.py", "inj/tool_metrics.py", "inj/gen_tool2.py", "inj/build_v27.py",
          "inj/gates_base23.py", "inj/run_release_base23.sh", "inj/benign_multi_fpr.py"]:
    if os.path.exists(p):
        ops.append(CommitOperationAdd(f"code/{p}", p))
for o in ops:   # leak check (user name / cluster paths) on every small file
    s = o.path_or_fileobj if isinstance(o.path_or_fileobj, bytes) else (open(o.path_or_fileobj, "rb").read() if os.path.getsize(o.path_or_fileobj) < 5e6 else b"")
    assert b"awu" + b"hrmann" not in s and b"/fast/" not in s and b"/lustre/" not in s, o.path_in_repo
print(len(ops), "files")
if "--dry" not in sys.argv:
    api = HfApi(); info = api.create_commit(REPO, operations=ops, commit_message="v2.3: trained on the small v2.7 data (far fewer false alarms on terse tool output)")
    api.create_tag(REPO, tag="v2.3", revision=info.oid); print(REPO, info.oid, "tagged v2.3")
