"""Adds onnx/model_uint8.onnx next to onnx/model.onnx.   python release/add_uint8_onnx.py DIR [OUT_DIR]
uint8 weights per channel for the token embeddings, the attention projections and the first MLP projection; the second MLP projection stays float because its inputs have outliers (recipe of sno-lab/multilingual-reranker-small-int8, Apache-2.0).
Unsigned because signed 8-bit weights overflow on AVX2 CPUs without VNNI. Speed and agreement: release/quant_cpu.py."""
import os, re, sys
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else f"{d}/onnx"; pre = f"{out}/pre.onnx"; quant_pre_process(f"{d}/onnx/model.onnx", pre, skip_symbolic_shape=True)
g = onnx.load(pre, load_external_data=False).graph; eight = re.compile(r"(attn/Wqkv|attn/Wo|mlp/Wi)/MatMul$|tok_embeddings/Gather$"); hit = [n.name for n in g.node if eight.search(n.name)]; assert len(hit) % 3 == 1, len(hit)
quantize_dynamic(pre, f"{out}/model_uint8.onnx", weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=[n.name for n in g.node if n.op_type in ("MatMul", "Gemm", "Gather") and n.name not in hit]); os.remove(pre)
print("model_uint8.onnx", os.path.getsize(f"{out}/model_uint8.onnx") // 10 ** 6, "MB,", len(hit), "nodes", flush=True)
