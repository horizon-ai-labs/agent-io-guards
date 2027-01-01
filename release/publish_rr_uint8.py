"""Adds onnx/model_uint8.onnx and its check to a reranker repository.  python release/publish_rr_uint8.py small|base QUANT_JOB_DIR [--push]   then release/add_sha256sums.py --only, check_sha256sums.py --only"""
import ast, json, os, sys
from huggingface_hub import CommitOperationAdd as Add, HfApi, hf_hub_download
size, job = sys.argv[1:3]; name = f"multilingual-reranker-{size}"; repo = "Horizon-Labs/" + name; api = HfApi()
R = {l.split()[1]: ast.literal_eval(l[l.index("{"):]) for l in open(f"{job}/logs/main.log") if l.startswith(name + " ")}; R = {k: R[k] for k in ("float", "gather", "uint8")}; f, u = R["float"], R["uint8"]
t = open(hf_hub_download(repo, "README.md", force_download=True)).read(); ls = t.split("\n"); i = next(n for n, l in enumerate(ls) if l.startswith("- `onnx/model_quantized.onnx` (int8 embeddings")); assert "model_uint8" not in t
ls.insert(i + 1, f"- `onnx/model_uint8.onnx` (most weights 8-bit, {u['mb']:.0f} MB, added January 2027): the smallest file, and faster on server CPUs with VNNI instructions. On an AMD EPYC 9654, one thread, a pair with 512 tokens takes {u['ms_512tok_1thr']:.0f} ms instead of {f['ms_512tok_1thr']:.0f} ms, one with 128 tokens {u['ms_128tok_1thr']:.0f} ms instead of {f['ms_128tok_1thr']:.0f} ms. "
  f"On CPUs with only AVX2, expect about the same speed as the float file. The ranking quality is nearly the same: mean nDCG@10 {u['figure_mean']:.3f} against {f['figure_mean']:.3f} on a sample of 25 queries from each of eight test sets. Scores move by {u['mean_change']:.3f} on average (sigmoid scale), and {100 * (1 - u['same_decision']):.1f}% of {u['texts']:,} pairs change sides at 0.5, so check your cut-off if you use one. "
  "Checked with inputs up to 512 tokens, not with long documents. The recipe comes from [sno-lab/multilingual-reranker-small-int8](https://huggingface.co/sno-lab/multilingual-reranker-small-int8).")
j = ls.index("## Changelog"); assert ls[j + 1] == ""; ls.insert(j + 2, "- **2027-01-01** (weights unchanged): `onnx/model_uint8.onnx` added, a smaller file that is faster on many server CPUs."); card = "\n".join(ls)
chk = json.dumps(dict(cpu="AMD EPYC 9654 (AVX-512 VNNI)", onnxruntime="1.23.2", max_tokens=512, script="code/release/quant_cpu.py", note="mb = file size; ms = median per pair", files={k: v for k, v in R.items()}), indent=1)
ops = [Add("onnx/model_uint8.onnx", f"{job}/quant/{name}/uint8.onnx"), Add("onnx/uint8_check.json", chk.encode()), Add("code/release/add_uint8_onnx.py", "release/add_uint8_onnx.py"), Add("code/release/quant_cpu.py", "release/quant_cpu.py"), Add("README.md", card.encode())]
for o in ops:
    p = o.path_or_fileobj; b = p if isinstance(p, bytes) else open(p, "rb").read(); assert not [x for x in (os.environ.get("HF_TOKEN"), os.environ.get("GH_TOKEN"), *os.environ["LEAK_PATTERNS"].split(",")) if x and x.encode() in b], o.path_in_repo; print(o.path_in_repo, len(b))
print(ls[i + 1]); 
if "--push" in sys.argv: print(api.create_commit(repo, operations=ops, commit_message="onnx/model_uint8.onnx: smaller, faster on CPUs with VNNI; check and card note").oid)
