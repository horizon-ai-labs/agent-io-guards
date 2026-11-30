"""LoRA SFT of the policy-following guard LLM (Product 28) on Tinker. Runs as a compute CPU job (it drives Tinker step by step).
Loss only on the assistant answer (COMPLIANT / VIOLATION + rules + reason). Checkpoints use a TTL (storage is billed); the final adapter is
saved externally, downloaded to OUT/adapter (PEFT format) and its tinker path recorded.
python guardllm/train_tinker.py SFT_DIR OUT_DIR [--seed 0] [--rank 32] [--lr 2e-4] [--bs 64] [--epochs 1] [--base Qwen/Qwen3.5-4B] [--max-steps N] [--no-download]"""
import json, math, os, random, sys, time, urllib.request
import pandas as pd
import tinker
from tinker import types

SFT, OUT = sys.argv[1:3]; arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SEED, RANK, LR, BS, EP, BASE = arg("--seed", 0), arg("--rank", 32), arg("--lr", 2e-4), arg("--bs", 64), arg("--epochs", 1.0), arg("--base", "Qwen/Qwen3.5-4B")
MAXLEN = 6144; os.makedirs(OUT, exist_ok=True); log = open(f"{OUT}/train_log.jsonl", "a")
sc = tinker.ServiceClient(); tc = sc.create_lora_training_client(base_model=BASE, rank=RANK, seed=SEED, train_unembed=False)   # no lm_head LoRA: vLLM / PEFT serving compatibility
tok = tc.get_tokenizer()
END = tok.encode("<|im_end|>", add_special_tokens=False)


def datum(msgs):
    m = json.loads(msgs)
    p = tok.encode(tok.apply_chat_template(m[:2], add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False)
    c = tok.encode(m[2]["content"], add_special_tokens=False) + END
    p = p[-(MAXLEN - len(c)):] if len(p) + len(c) > MAXLEN else p   # (content was already cut at 12k chars; this is a guard)
    full = p + c; w = [0.0] * (len(p) - 1) + [1.0] * len(c)
    return types.Datum(model_input=types.ModelInput.from_ints(tokens=full[:-1]), loss_fn_inputs=dict(target_tokens=full[1:], weights=w)), len(full)


def nll(out, data):
    tot = n = 0.0
    for o, d in zip(out.loss_fn_outputs, data):
        lp = o["logprobs"]; lp = lp.tolist() if hasattr(lp, "tolist") else lp; w = d.loss_fn_inputs["weights"]; w = w.tolist() if hasattr(w, "tolist") else w
        tot -= sum(a * b for a, b in zip(lp, w)); n += sum(w)
    return tot / max(n, 1)


tr = pd.read_parquet(f"{SFT}/train.parquet"); va = pd.read_parquet(f"{SFT}/val.parquet"); va = va.sample(n=min(256, len(va)), random_state=0)
idx = list(range(len(tr))); random.Random(SEED).shuffle(idx); steps = int(math.ceil(len(idx) * EP / BS))
steps = min(steps, arg("--max-steps", steps))
V = [datum(m)[0] for m in va.messages]; t0 = time.time(); toks = 0
print(json.dumps(dict(base=BASE, seed=SEED, rank=RANK, lr=LR, bs=BS, epochs=EP, steps=steps, train=len(tr))), flush=True)
for step in range(steps):
    b = [idx[(step * BS + i) % len(idx)] for i in range(BS)]; data, lens = zip(*[datum(tr.messages.iloc[i]) for i in b]); toks += sum(lens)
    lr = LR * min(1.0, (step + 1) / 20) * max(0.0, 1 - step / steps) if steps > 20 else LR   # 20-step warm-up, linear decay
    fb = tc.forward_backward(list(data), "cross_entropy"); op = tc.optim_step(types.AdamParams(learning_rate=lr))
    loss = nll(fb.result(), data); op.result(); rec = dict(step=step, loss=round(loss, 4), lr=lr, tokens=toks, sec=round(time.time() - t0))
    if step % 50 == 0 or step == steps - 1:
        rec["val_loss"] = round(sum(nll(tc.forward(V[i:i + 64], "cross_entropy").result(), V[i:i + 64]) * len(V[i:i + 64]) for i in range(0, len(V), 64)) / len(V), 4)
    if step and step % 200 == 0:
        rec["state"] = tc.save_state(name=f"s{SEED}-step{step}", ttl_seconds=7 * 86400).result().path
    log.write(json.dumps(rec) + "\n"); log.flush()
    if step % 10 == 0 or "val_loss" in rec:
        print(json.dumps(rec), flush=True)
if "--no-download" in sys.argv:
    sys.exit(0)
path = tc.save_weights_external(name=f"guard-s{SEED}", ttl_seconds=21 * 86400).result().path
urls = sc.create_rest_client().get_external_weights_urls(path).result().urls; os.makedirs(f"{OUT}/adapter", exist_ok=True)
for name, u in urls.items():
    urllib.request.urlretrieve(u, f"{OUT}/adapter/{os.path.basename(name)}")
json.dump(dict(tinker_path=path, base=BASE, seed=SEED, steps=steps, tokens=toks, files=sorted(os.listdir(f"{OUT}/adapter"))), open(f"{OUT}/done.json", "w"), indent=1)
print("done", path, flush=True)
