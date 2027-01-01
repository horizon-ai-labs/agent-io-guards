"""Smaller and faster ONNX files for CPUs, compared with the float file on real texts.   python release/quant_cpu.py TASK OUT REPO [REPO ...]      TASK = guard | rerank | zeroshot
Candidates, all with the int8 token-embedding table of today's model_quantized.onnx ("gather"):
  uint8    + dynamic uint8 weights per channel for the attention projections and the first MLP projection, second MLP projection float (recipe of sno-lab/multilingual-reranker-small-int8, Apache-2.0: its inputs have outliers)
  w8, w4   + MatMulNBits with 8 or 4 bits per weight in blocks of 32, activations in int8 per block (accuracy_level 4)
Per file: size, mean and largest change of the score, share of equal decisions, task figure, milliseconds per text at 128 and 512 tokens with 1 and 4 threads. -> OUT/<repo name>/*.onnx and OUT/<repo name>.json"""
import glob, json, math, os, re, sys, time
import numpy as np, onnx, onnxruntime as ort, pandas as pd
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoTokenizer
TASK, OUT, W = sys.argv[1], sys.argv[2], os.environ.get("WORKSPACE", ".")
print("onnxruntime", ort.__version__, [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0], [f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8") if f in open("/proc/cpuinfo").read()], flush=True)


def session(p, n): so = ort.SessionOptions(); so.intra_op_num_threads = n; return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])


def groups():
    """[(name, [(texts, text_pairs or None, gold)])]: one entry = one forward pass"""
    if TASK == "guard":
        for p in sorted(glob.glob(f"{W}/.gated/eval/*.parquet") + glob.glob(f"{os.environ['GUARD_EVAL']}/*.parquet")):
            d = pd.read_parquet(p); d = d.sample(min(len(d), 60), random_state=0); yield os.path.basename(p)[:-8], [([t], None, None) for t in d.text]
    elif TASK == "rerank":
        for n in ("miracl_de", "miracl_zh", "miracl_ar", "wiki_en", "esci_jp", "esci_us", "rubq", "askubuntu"):
            d = pd.read_parquet(f"{W}/rerank/evals/{n}.parquet").head(25); yield n, [([q] * min(30, len(c)), list(c)[:30], list(r)[:30]) for q, c, r in zip(d["query"], d.docs, d.rels)]
    else:
        for n, k in (("sib200", 100), ("agnews", 100), ("massive", 25), ("emotion", 100)):
            d = json.load(open(f"{W}/zeroshot/evals/{n}.json")); h = [d["template"].format(l) for l in d["labels"]]
            yield n, [([i["text"]] * len(h), h, i["gold"]) for i in d["items"][:: max(1, len(d["items"]) // k)][:k]]


def score(lo): return 1 / (1 + np.exp(-lo[:, 0])) if lo.shape[1] == 1 else (np.exp(lo) / np.exp(lo).sum(1, keepdims=True))[:, 1]


def figure(s, gold):   # nDCG@10 / top label right
    if TASK == "zeroshot": return float(s.argmax() == gold)
    dcg = lambda r: sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(r[:10])); return dcg([gold[i] for i in np.argsort(-s, kind="stable")]) / max(dcg(sorted(gold, reverse=True)), 1e-9)


for repo in sys.argv[3:]:
    get = lambda f: f"{repo}/{f}" if os.path.isdir(repo) else hf_hub_download(repo, f); name = os.environ.get("NAME") or repo.split("/")[1]; d = f"{OUT}/{name}"; os.makedirs(d, exist_ok=True); src = get("onnx/model.onnx"); tok = AutoTokenizer.from_pretrained(repo); F = {"float": src, "gather": get("onnx/model_quantized.onnx")}
    quant_pre_process(src, f"{d}/pre.onnx", skip_symbolic_shape=True); g = onnx.load(f"{d}/pre.onnx", load_external_data=False).graph; M = [n.name for n in g.node if n.op_type in ("MatMul", "Gemm")]
    eight = re.compile(r"(attn/Wqkv|attn/Wo|mlp/Wi)/MatMul$"); hit = [n for n in M if eight.search(n)]; L = len({re.search(r"layers\.?/?(\d+)", n).group(1) for n in hit}); assert hit and len(hit) == 3 * L, (L, M[:12]); emb = [n.name for n in g.node if n.op_type == "Gather" and n.name.endswith("tok_embeddings/Gather")]; assert len(emb) == 1, emb
    quantize_dynamic(f"{d}/pre.onnx", f"{d}/uint8.onnx", weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=[n.name for n in g.node if n.op_type in ("MatMul", "Gemm", "Gather") and n.name not in hit + emb]); F["uint8"] = f"{d}/uint8.onnx"
    for b in (8, 4):
        try:
            q = MatMulNBitsQuantizer(onnx.load(F["gather"]), algo_config=DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4, bits=b)); q.process(); q.model.save_model_to_file(f"{d}/w{b}.onnx", use_external_data_format=False); session(f"{d}/w{b}.onnx", 1); F[f"w{b}"] = f"{d}/w{b}.onnx"
        except Exception as e: print("w", b, "failed", repr(e)[:400], flush=True)
    os.remove(f"{d}/pre.onnx"); R = {}; ref = None; G = [(n, [(tok(*([t, p] if p else [t]), padding=True, truncation=True, max_length=512, return_tensors="np"), y) for t, p, y in x]) for n, x in groups()]
    for k, p in F.items():
        s = session(p, 8); S = {n: [score(s.run(None, {c: e[c] for c in ("input_ids", "attention_mask")})[0]) for e, _ in x] for n, x in G}; a = np.concatenate([v for x in S.values() for v in x]); ref = a if ref is None else ref; r = R[k] = dict(mb=os.path.getsize(p) / 1e6, mean_change=float(np.abs(a - ref).mean()), max_change=float(np.abs(a - ref).max()), same_decision=float(((a > .5) == (ref > .5)).mean()), texts=len(a))
        if TASK != "guard": r["figure"] = {n: float(np.mean([figure(v, y) for v, (_, y) in zip(S[n], x)])) for n, x in G}; r["figure_mean"] = float(np.mean(list(r["figure"].values())))
        for th in (1, 4):
            s = session(p, th)
            for n in (128, 512):
                e = dict(input_ids=np.random.default_rng(0).integers(1000, 200000, (1, n)), attention_mask=np.ones((1, n), np.int64)); T = []
                for _ in range(12): t = time.time(); s.run(None, e); T.append(time.time() - t)
                r[f"ms_{n}tok_{th}thr"] = float(np.median(T[2:]) * 1000)
        print(name, k, {x: round(y, 4) for x, y in r.items() if x != "figure"}, flush=True)
    json.dump(R, open(f"{OUT}/{name}.json", "w"), indent=1)
