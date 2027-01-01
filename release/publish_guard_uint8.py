"""Adds onnx/model_uint8.onnx and its check to a guard repository.  LEAK_PATTERNS=a,b python release/publish_guard_uint8.py small|base JOB_DIR [--push]   then release/add_sha256sums.py --only, check_sha256sums.py --only"""
import json, os, sys
from huggingface_hub import CommitOperationAdd as Add, HfApi, hf_hub_download
size, job = sys.argv[1:3]; repo = f"Horizon-Labs/prompt-injection-guard-{size}"; api = HfApi(); D = f"{job}/guard_uint8/{size}"; R = json.load(open(f"{D}/check.json")); a = R["all"]; mb = os.path.getsize(f"{D}/onnx/model_uint8.onnx") / 1e6
pc = lambda k, f: f"{100 * a[k][f]:.1f}%"; same = lambda k: a[k]["only_float"] + a[k]["only_uint8"]; n = a["attacks@0.5"]["n"] + a["harmless@0.5"]["n"]; flips = same("attacks@0.5") + same("harmless@0.5")
worst = max((x["float"] - x["uint8"], s, x["float"], x["uint8"]) for s, r in R.items() if s != "all" for k, x in r.items() if k == "attacks@0.5")
speed = {"small": "On an AMD EPYC 9654, one thread, a text of 128 tokens takes 61 ms instead of 114 ms, and one of 512 tokens 308 ms instead of 519 ms.",
         "base": "We measured our reranker of the same size and architecture on an AMD EPYC 9654, one thread: 678 ms instead of 1,265 ms for 512 tokens."}[size]
note = (f"`onnx/model_uint8.onnx` (most weights 8-bit, {mb:.0f} MB, added January 2027) is the smallest file, and faster on server CPUs with VNNI instructions. {speed} On CPUs with only AVX2, expect about the speed of the float file; in the browser it can be slower than `model_quantized.onnx`.\n\n"
        f"Compared with the float file on {n:,} labelled texts from {len(R) - 1} evaluation sets (at most 300 per set and label, first 512 tokens):\n\n| | Threshold | float | uint8 |\n|---|---|---|---|\n"
        + "\n".join(f"| {t} | {th} | {pc(f'{k}@{th}', 'float')} | {pc(f'{k}@{th}', 'uint8')} |" for t, k in (("Attacks caught", "attacks"), ("False alarms on harmless texts", "harmless")) for th in ("0.5", "0.9"))
        + f"\n\nAt 0.5, {flips} of the {n:,} decisions differ ({100 * flips / n:.1f}%). The largest loss on one set is on `{worst[1]}`: {100 * worst[2]:.1f}% to {100 * worst[3]:.1f}% of attacks caught. These sets are partly hard on purpose, so the false-alarm rate here is not the one to expect on your traffic. "
        "We did not check long documents with this file. Per-set numbers: `onnx/uint8_check.json`. The recipe comes from [sno-lab/multilingual-reranker-small-int8](https://huggingface.co/sno-lab/multilingual-reranker-small-int8).")
t = open(hf_hub_download(repo, "README.md", force_download=True)).read(); ls = t.split("\n"); assert "model_uint8" not in t
i = ls.index("### ONNX / transformers.js"); e = next(j for j in range(i + 1, len(ls)) if ls[j].startswith("##")); ls[e:e] = ["#### 8-bit file for CPUs", "", *note.split("\n"), ""]
j = ls.index("## Changelog"); assert ls[j + 1] == ""; ls.insert(j + 2, "- **2027-01-01** (weights unchanged): `onnx/model_uint8.onnx` added, a smaller file that is faster on many server CPUs."); card = "\n".join(ls)
ops = [Add("onnx/model_uint8.onnx", f"{D}/onnx/model_uint8.onnx"), Add("onnx/uint8_check.json", json.dumps(R, indent=1).encode()), *[Add(f"code/release/{f}", f"release/{f}") for f in ("add_uint8_onnx.py", "guard_uint8_check.py")], Add("README.md", card.encode())]
for o in ops:
    p = o.path_or_fileobj; b = p if isinstance(p, bytes) else open(p, "rb").read(); assert not [x for x in (os.environ.get("HF_TOKEN"), os.environ.get("GH_TOKEN"), *os.environ["LEAK_PATTERNS"].split(",")) if x and x.encode() in b], o.path_in_repo; print(o.path_in_repo, len(b))
print("\n".join(ls[e - 4 : e + 20]))
if "--push" in sys.argv: print(api.create_commit(repo, operations=ops, commit_message="onnx/model_uint8.onnx: smaller, faster on CPUs with VNNI; check and card note").oid)
