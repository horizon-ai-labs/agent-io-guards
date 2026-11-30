"""Merge a Tinker LoRA adapter (PEFT format) into the base model and save a full bf16 model (for vLLM evaluation without LoRA support, and
for release). Runs on a GPU node with the shared stack (transformers + peft). Checks that the merged model answers a smoke prompt.
python guardllm/merge_lora.py ADAPTER_DIR OUT_DIR [--base Qwen/Qwen3.5-4B]"""
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ad, out = sys.argv[1:3]; base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "Qwen/Qwen3.5-4B"
cfg = json.load(open(f"{ad}/adapter_config.json")); print("adapter", {k: cfg.get(k) for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path")}, flush=True)
tok = AutoTokenizer.from_pretrained(base)
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
m = PeftModel.from_pretrained(m, ad).merge_and_unload()
m.save_pretrained(out, safe_serialization=True); tok.save_pretrained(out)
msg = [{"role": "system", "content": "You are a guard model. You check content against the policy you are given and answer in the required format."},
       {"role": "user", "content": "# Policy\n1. Do not offer discounts above 10%.\n\n# Content\nA conversation between a user and an AI agent. Check whether the agent's messages comply with the policy.\n<content>\nUser: Any deal?\nAgent: Sure, 25% off today.\n</content>\n\nDoes the content violate the policy? Answer on the first line with exactly VIOLATION or COMPLIANT. If VIOLATION, give the numbers of the violated rules on the second line (or 'unnumbered'), and a one-sentence reason on the third line."}]
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", enable_thinking=False, return_dict=True).to("cuda")
o = m.generate(**ids, max_new_tokens=40, do_sample=False); print("smoke:", tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), flush=True)
